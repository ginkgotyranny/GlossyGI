// What the CPU, the GPU and the NPU do in each frame: a recorder for the timeline chart
// (ohos/tools/timeline_chart.py). Off unless a front end starts it (ncr_replay --timeline, the app's
// --timeline): until then every hook returns at once and nothing changes.
//
// While it records:
// - GPU: every command buffer the Device begins gets a timestamp at its start (top of pipe); the
//   runtime names the passes it records into it (cbSegment), and a timestamp (bottom of pipe) ends each
//   one, the last just before the command buffer is ended. Every dispatch is followed by a full barrier,
//   so a segment is the GPU time of its pass, the barrier after it included.
// - CPU: intervals of the thread that drives the frame, by steady_clock: submits and fence waits, the
//   NPU's RunSync, the host's own computations (the MLP optimizer, the scene update), presentation. The
//   rest of the frame is command recording and the runtime's bookkeeping.
// - NPU: every RunSync, by the host's clock: the time the call blocks, the NPU's work plus the driver's
//   round trip (NNRt reports no device time).
// The GPU timestamps are written raw, each command buffer with the host times around its submit and its
// fence; the chart maps the GPU clock onto the host's: a command buffer cannot start before its submit
// began, nor end after its fence was seen signalled.
//
// One thread: the hooks are called from the thread that drives the frame (the NPU calls are synchronous
// on it), so there is no lock.
#pragma once
#include <vulkan/vulkan.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace replay
{
class Timeline
{
public:
    /// The host's lanes (the GPU's events come from the command buffers).
    enum Lane : int { kCpu = 0, kNpu = 2 };

    static int64_t now()
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    Timeline() = default;
    Timeline(const Timeline&) = delete;
    Timeline& operator=(const Timeline&) = delete;
    ~Timeline() { detach(); }

    /// The GPU side, once the device exists: a pool of timestamp queries on the queue's family. Without
    /// timestamps on that family (timestampValidBits 0) the GPU lane stays empty; the rest still records.
    void attach(VkPhysicalDevice physical, VkDevice device, uint32_t queueFamily)
    {
        detach();
        mDevice = device;
        VkPhysicalDeviceProperties properties;
        vkGetPhysicalDeviceProperties(physical, &properties);
        mPeriod = properties.limits.timestampPeriod;
        mDeviceName = properties.deviceName;
        uint32_t families = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &families, nullptr);
        std::vector<VkQueueFamilyProperties> queues(families);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &families, queues.data());
        mValidBits = queueFamily < families ? queues[queueFamily].timestampValidBits : 0;
        if (mValidBits != 0)
        {
            VkQueryPoolCreateInfo ci = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            ci.queryCount = kQueries;
            if (vkCreateQueryPool(device, &ci, nullptr, &mPool) != VK_SUCCESS) mPool = VK_NULL_HANDLE;
            // A second pool: a frame's command buffers may still be on the GPU when the next frame's begin (the
            // runtime's frame overlap), so two frames in a row do not share their queries.
            if (mPool && vkCreateQueryPool(device, &ci, nullptr, &mPools[1]) != VK_SUCCESS)
            {
                vkDestroyQueryPool(device, mPool, nullptr);
                mPool = VK_NULL_HANDLE;
            }
            mPools[0] = mPool;
        }
        std::printf("timeline: GPU timestamps %s (%u valid bits, %.3f ns per tick, compute and graphics %u)\n",
                    mPool ? "on" : "unavailable", mValidBits, mPeriod, properties.limits.timestampComputeAndGraphics);
    }

    void detach()
    {
        for (VkQueryPool& pool : mPools)
        {
            if (pool) vkDestroyQueryPool(mDevice, pool, nullptr);
            pool = VK_NULL_HANDLE;
        }
        mPool = VK_NULL_HANDLE;
    }

    /// Records the frames [first, first + count) of those counted by beginFrame (from 0), then writes
    /// them as JSON to `path`.
    void plan(uint32_t first, uint32_t count, const std::string& path)
    {
        mFirst = first;
        mCount = count;
        mPath = path;
    }

    /// A line about the run for the file's header (scene, resolution, settings).
    void info(const std::string& key, const std::string& value) { mInfo.push_back({key, value}); }

    /// What the network calls that follow work on (the runtime sets the batch: render, rhs, lhs), for their names.
    std::string tag;
    /// The frame, by the runtime's count, whose passes the command buffers begun now hold: the runtime sets it,
    /// and it is the frame after the one being run while that frame's first passes are recorded early.
    uint32_t owner = 0;

    bool active() const { return mActive; }
    bool written() const { return mWritten; }
    const std::string& path() const { return mPath; }

    /// The front end: before the frame's first work.
    void beginFrame()
    {
        mActive = !mWritten && mCounter >= mFirst && mCounter < mFirst + mCount;
        mCounter++;
        if (!mActive) return;
        mFrame = Frame();
        mFrame.index = mCounter - 1;
        // A command buffer the frame before did not wait for stays open: it is done in this frame, and listed here.
        mPool = mPools[mFrame.index & 1u];
        mNextQuery = 0;
        mResetPending = mPool != VK_NULL_HANDLE;
        mFrame.t0 = now();
    }

    /// After the frame's last work: keeps the frame (a command buffer's timestamps were read when it was
    /// waited for, cbDone; one still on the GPU is listed in the frame it is done in); after the last
    /// planned frame writes the file.
    void endFrame()
    {
        if (!mActive) return;
        mFrame.t1 = now();
        mFrame.owner = owner;
        mActive = false;
        if (!mOpen.empty()) mFrame.unfinished = (uint32_t)mOpen.size();
        mFrames.push_back(std::move(mFrame));
        if (mFrames.size() >= mCount)
        {
            mOpen.clear();
            write();
        }
    }

    /// A frame that does not run to its end (the scene is left): not kept, and not counted as recorded.
    void abandonFrame()
    {
        if (!mActive) return;
        mActive = false;
        mCounter--;
    }

    void host(Lane lane, const char* kind, const std::string& name, int64_t t0, int64_t t1)
    {
        if (!mActive) return;
        mFrame.host.push_back({lane, kind, name, t0, t1});
    }

    /// A number that says something about the frame, e.g. how many glossy pixels it has.
    void value(const char* name, double v)
    {
        if (!mActive) return;
        mFrame.values.emplace_back(name, v);
    }

    // ---- GPU: called by the Device and the runtime.

    /// After vkBeginCommandBuffer. `label` names the whole command buffer when nothing names its parts.
    void cbBegin(VkCommandBuffer cb, const char* label)
    {
        if (!mActive) return;
        Cb& c = mOpen[cb];
        c = Cb();
        c.open = label ? label : "";
        c.owner = owner;
        c.pool = mPool;
        if (!mPool) return;
        if (mResetPending)
        {
            // In the frame's first command buffer, before any of the frame's timestamps (begin order is
            // submit order in the runtime and the app).
            vkCmdResetQueryPool(cb, mPool, 0, kQueries);
            mResetPending = false;
        }
        c.start = query(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
    }

    /// The runtime is about to record the pass `name` into `cb`: the pass recorded before it ends here.
    void cbSegment(VkCommandBuffer cb, const std::string& name)
    {
        if (!mActive) return;
        auto it = mOpen.find(cb);
        if (it == mOpen.end()) return;
        Cb& c = it->second;
        if (!c.open.empty()) c.segments.push_back({c.open, query(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT)});
        c.open = name;
    }

    /// Before vkEndCommandBuffer: the last pass ends.
    void cbClose(VkCommandBuffer cb)
    {
        if (!mActive) return;
        auto it = mOpen.find(cb);
        if (it == mOpen.end()) return;
        Cb& c = it->second;
        if (!c.open.empty() || c.segments.empty())
            c.segments.push_back({c.open.empty() ? std::string("(unnamed)") : c.open, query(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT)});
        c.open.clear();
    }

    /// The host times around vkQueueSubmit.
    void cbSubmitted(VkCommandBuffer cb, int64_t t0, int64_t t1, bool async)
    {
        if (!mActive) return;
        auto it = mOpen.find(cb);
        if (it == mOpen.end()) return;
        it->second.submit0 = t0;
        it->second.submit1 = t1;
        it->second.async = async;
        host(kCpu, "submit", "vkQueueSubmit: " + summary(it->second), t0, t1);
    }

    /// The host waited for the command buffer's fence from `waitStart` and saw it signalled at `t`.
    void cbDone(VkCommandBuffer cb, int64_t waitStart, int64_t t)
    {
        auto it = mOpen.find(cb);
        if (it == mOpen.end()) return;
        if (!mActive)
        {
            mOpen.erase(it);   // done outside the recorded frames
            return;
        }
        Cb& c = it->second;
        c.waitStart = waitStart;
        c.done = t;
        // Its fence was waited for: its timestamps are available, in the pool of the frame it was begun in.
        auto read = [&](uint32_t query) -> uint64_t {
            uint64_t value = 0;
            if (query == kNone || !c.pool) return 0;
            if (vkGetQueryPoolResults(mDevice, c.pool, query, 1, sizeof(value), &value, sizeof(value), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return 0;
            return value;
        };
        c.ticks.push_back(read(c.start));
        for (const auto& segment : c.segments) c.ticks.push_back(read(segment.second));
        host(kCpu, "wait-gpu", summary(c), waitStart, t);
        mFrame.cbs.push_back(std::move(c));
        mOpen.erase(it);
    }

private:
    static constexpr uint32_t kQueries = 4096;
    static constexpr uint32_t kNone = UINT32_MAX;

    struct Event
    {
        int lane;
        const char* kind;
        std::string name;
        int64_t t0, t1;
    };
    struct Cb
    {
        std::string open;                                       // the segment being recorded
        uint32_t start = kNone;                                 // query of the start timestamp
        std::vector<std::pair<std::string, uint32_t>> segments; // name, query of its end
        int64_t submit0 = 0, submit1 = 0, waitStart = 0, done = 0;
        bool async = false;
        uint32_t owner = 0;                                     // the runtime's frame its passes belong to
        VkQueryPool pool = VK_NULL_HANDLE;                      // of the frame it was begun in
        std::vector<uint64_t> ticks;                            // read when it is done: start, then each segment's end
    };
    struct Frame
    {
        uint32_t index = 0, owner = 0;   // owner: the runtime's count of this frame
        int64_t t0 = 0, t1 = 0;
        std::vector<Event> host;
        std::vector<std::pair<std::string, double>> values;
        std::vector<Cb> cbs;
        bool overflow = false;
        uint32_t unfinished = 0;
    };

    uint32_t query(VkCommandBuffer cb, VkPipelineStageFlagBits stage)
    {
        if (!mPool) return kNone;
        if (mNextQuery >= kQueries)
        {
            mFrame.overflow = true;
            return kNone;
        }
        vkCmdWriteTimestamp(cb, stage, mPool, mNextQuery);
        return mNextQuery++;
    }

    static std::string summary(const Cb& c)
    {
        std::string text;
        for (const auto& segment : c.segments) text += (text.empty() ? "" : " + ") + segment.first;
        return text;
    }

    static std::string quote(const std::string& s)
    {
        std::string out = "\"";
        for (char ch : s)
        {
            if (ch == '"' || ch == '\\') out += '\\';
            if ((unsigned char)ch < 0x20) { out += ' '; continue; }
            out += ch;
        }
        return out + "\"";
    }

    void write()
    {
        mWritten = true;
        std::ofstream f(mPath, std::ios::binary);
        if (!f)
        {
            std::printf("timeline: cannot write %s\n", mPath.c_str());
            return;
        }
        f << "{\"version\":1,\"device\":" << quote(mDeviceName) << ",\"timestampPeriod\":" << mPeriod << ",\"timestampValidBits\":" << mValidBits;
        f << ",\"info\":{";
        for (size_t i = 0; i < mInfo.size(); i++) f << (i ? "," : "") << quote(mInfo[i].first) << ":" << quote(mInfo[i].second);
        f << "},\"frames\":[";
        for (size_t i = 0; i < mFrames.size(); i++)
        {
            const Frame& fr = mFrames[i];
            f << (i ? ",\n" : "\n") << "{\"index\":" << fr.index << ",\"owner\":" << fr.owner << ",\"t0\":" << fr.t0 << ",\"t1\":" << fr.t1 << ",\"overflow\":" << (fr.overflow ? "true" : "false")
              << ",\"unfinished\":" << fr.unfinished << ",\"values\":{";
            for (size_t k = 0; k < fr.values.size(); k++) f << (k ? "," : "") << quote(fr.values[k].first) << ":" << fr.values[k].second;
            f << "},\"host\":[";
            for (size_t k = 0; k < fr.host.size(); k++)
            {
                const Event& e = fr.host[k];
                f << (k ? "," : "") << "[" << e.lane << "," << quote(e.kind) << "," << quote(e.name) << "," << e.t0 << "," << e.t1 << "]";
            }
            f << "],\"cbs\":[";
            for (size_t k = 0; k < fr.cbs.size(); k++)
            {
                const Cb& c = fr.cbs[k];
                f << (k ? "," : "") << "{\"submit\":[" << c.submit0 << "," << c.submit1 << "],\"wait\":" << c.waitStart << ",\"done\":" << c.done
                  << ",\"async\":" << (c.async ? "true" : "false") << ",\"owner\":" << c.owner << ",\"names\":[";
                for (size_t s = 0; s < c.segments.size(); s++) f << (s ? "," : "") << quote(c.segments[s].first);
                f << "],\"ticks\":[";
                for (size_t s = 0; s < c.ticks.size(); s++) f << (s ? "," : "") << c.ticks[s];
                f << "]}";
            }
            f << "]}";
        }
        f << "\n]}\n";
        std::printf("timeline: %zu frames written to %s\n", mFrames.size(), mPath.c_str());
    }

    VkDevice mDevice = VK_NULL_HANDLE;
    VkQueryPool mPool = VK_NULL_HANDLE;   // of the frame being recorded
    VkQueryPool mPools[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    float mPeriod = 1.0f;
    uint32_t mValidBits = 0;
    std::string mDeviceName;
    uint32_t mFirst = 0, mCount = 0, mCounter = 0;
    std::string mPath;
    std::vector<std::pair<std::string, std::string>> mInfo;
    bool mActive = false, mWritten = false, mResetPending = false;
    uint32_t mNextQuery = 0;
    Frame mFrame;
    std::map<VkCommandBuffer, Cb> mOpen;
    std::vector<Frame> mFrames;
};

/// The recorder a front end started, if any (one per process).
inline Timeline* gTimeline = nullptr;

/// The recorder if it is recording this frame, else null: the hooks' test.
inline Timeline* recording() { return gTimeline && gTimeline->active() ? gTimeline : nullptr; }
}  // namespace replay
