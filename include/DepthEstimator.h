#pragma once
// DepthEstimator.h — C++ side of the AI bridge (Member 3 + Member 5)
//
// Runs ai/depth_estimation.py as a child process on a worker thread so the
// render loop never blocks (requirement 4.1). The contract between the two
// sides is documented in docs/INTERFACES.md.

#include <atomic>
#include <chrono>
#include <mutex>
#include <string>
#include <thread>

enum class DepthJobState { Idle, Running, Finished };

struct DepthJobResult {
    bool ok = false;
    std::string rgbPath;     // preprocessed photo (EXIF-rotated, resized)  -> texture
    std::string depthPath;   // 16-bit PNG, 1.0 = nearest                   -> geometry
    std::string maskPath;    // optional subject matte (8-bit)              -> cut-out
    std::string albedoPath;  // optional intrinsic albedo (shading removed) -> relighting
    std::string peoplePath;  // optional instance labels (0 = bg, k = subject rank k) -> subject picker
    std::string error;       // human-readable failure reason
    std::string log;         // full stdout/stderr of the Python process
    double seconds = 0.0;    // wall-clock time including Python start-up
    // Full-3D completion job (ai/image_to_3d.py, TripoSR): a closed 360-degree textured mesh.
    bool full3d = false;     // this result comes from the full-3D job
    std::string objPath;     // <name>_full3d.obj (+Y up, the photo camera looks down -Z)
    std::string texPath;     // <name>_full3d.png atlas
};

struct DepthEstimatorConfig {
    std::string pythonExe;   // e.g. "python3", or a venv interpreter
    std::string scriptPath;  // ai/depth_estimation.py
    std::string outputDir;   // where results are written (cache/)
    std::string device = "auto";   // auto | cpu | cuda | mps
    std::string model = "small";   // small | base | large
    bool dummy = false;      // synthetic depth, no model (pipeline testing)
    bool full3d = true;      // after depth, predict the hidden back with TripoSR (ai/image_to_3d.py)
};

class DepthEstimator {
public:
    ~DepthEstimator();

    DepthEstimatorConfig config;

    // Returns false if a job is already running.
    bool start(const std::string& imagePath);
    // Full-3D completion from the preprocessed photo + subject matte of a finished depth job.
    bool startFull3D(const std::string& rgbPath, const std::string& maskPath, const std::string& stem);
    bool busy() const { return state_.load() == DepthJobState::Running; }
    double elapsedSeconds() const;

    // Returns true exactly once per finished job and moves the result out.
    bool poll(DepthJobResult& out);

private:
    static DepthJobResult runJob(DepthEstimatorConfig cfg, std::string imagePath);
    static DepthJobResult runFull3DJob(DepthEstimatorConfig cfg, std::string rgbPath, std::string maskPath,
                                       std::string stem);
    template <class F> bool launch(F job);

    std::thread worker_;
    std::atomic<DepthJobState> state_{DepthJobState::Idle};
    std::mutex mutex_;
    DepthJobResult result_;
    std::chrono::steady_clock::time_point startTime_;
};

// Picks a sensible interpreter: $P2S_PYTHON, then ai/.venv, then python3/python.
std::string defaultPythonExecutable(const std::string& projectRoot);
