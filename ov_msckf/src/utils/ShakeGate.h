#ifndef OV_MSCKF_SHAKEGATE_H
#define OV_MSCKF_SHAKEGATE_H

#include <algorithm>
#include <cmath>
#include <deque>

namespace ov_msckf {

/**
 * @brief How much the accelerometer is shaking sideways, as 0 (calm) to 1 (shaking), so the propagator can pick its noise.
 *
 * Shake = standard deviation of (reading - centred 9-sample mean) over a short window, the larger of the IMU x and y axes.
 * Shaking counts at once; calm only after `hold_s` without any shaking. Anything unknown (too few samples, a hole in the
 * data, a clock step, a non-finite reading) counts as shaking.
 */
class ShakeGate {
public:
  /// @param limit shake (m/s^2) from which the result is 1; it is 0 below half of it
  explicit ShakeGate(double limit = 0.10) : _limit(limit) {}

  void feed(double t, double ax, double ay) {
    if (!std::isfinite(t) || !std::isfinite(ax) || !std::isfinite(ay)) {
      reset();
      return;
    }
    if (!_raw.empty() && t == _raw.back().t)
      return;
    if (!_raw.empty() && (t < _raw.back().t || t - _raw.back().t > max_gap_s))
      reset();
    _raw.push_back({t, ax, ay});
    if (_raw.size() < mean_samples)
      return;
    double mx = 0, my = 0;
    for (const auto &s : _raw) {
      mx += s.x / mean_samples;
      my += s.y / mean_samples;
    }
    const Sample mid = _raw[mean_samples / 2];
    _raw.pop_front();
    _fast.push_back({mid.t, mid.x - mx, mid.y - my});
    while (_fast.back().t - _fast.front().t > window_s)
      _fast.pop_front();
    if (_fast.size() < min_samples)
      return;
    // Stamped with the newest reading used, so a query never sees the future
    _levels.push_back({t, level(shake())});
    while (_levels.back().t - _levels.front().t > keep_s)
      _levels.pop_front();
  }

  /// Largest level in the `hold_s` up to t (same clock as feed)
  double at(double t) const {
    if (_levels.empty() || _levels.front().t > t - hold_s)
      return 1.0;
    double newest = _levels.front().t, out = 0.0;
    for (const auto &l : _levels) {
      if (l.t > t)
        break;
      newest = l.t;
      if (l.t >= t - hold_s)
        out = std::max(out, l.value);
    }
    return (t - newest > max_gap_s) ? 1.0 : out;
  }

private:
  struct Sample {
    double t, x, y;
  };
  struct Level {
    double t, value;
  };

  static constexpr size_t mean_samples = 9;
  static constexpr size_t min_samples = 30;
  static constexpr double window_s = 0.3;
  static constexpr double hold_s = 2.0;
  static constexpr double max_gap_s = 0.1;
  static constexpr double keep_s = 10.0;

  void reset() {
    _raw.clear();
    _fast.clear();
    _levels.clear();
  }

  double shake() const {
    double sx = 0, sy = 0, sxx = 0, syy = 0;
    for (const auto &s : _fast) {
      sx += s.x;
      sy += s.y;
      sxx += s.x * s.x;
      syy += s.y * s.y;
    }
    const double n = (double)_fast.size();
    return std::sqrt(std::max({sxx / n - sx * sx / (n * n), syy / n - sy * sy / (n * n), 0.0}));
  }

  double level(double shake) const { return std::min(1.0, std::max(0.0, 2.0 * shake / _limit - 1.0)); }

  double _limit;
  std::deque<Sample> _raw, _fast;
  std::deque<Level> _levels;
};

} // namespace ov_msckf

#endif // OV_MSCKF_SHAKEGATE_H
