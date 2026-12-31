// Checks ShakeGate and NoiseManager::for_shake without any data. Returns non-zero on failure.

#include <cmath>
#include <cstdio>
#include <limits>

#include "utils/NoiseManager.h"
#include "utils/ShakeGate.h"

using ov_msckf::NoiseManager;
using ov_msckf::ShakeGate;

static int failures = 0;
static void check(bool ok, const char *what) {
  if (!ok) {
    std::printf("FAILED: %s\n", what);
    failures++;
  }
}

int main() {
  // 40 Hz sideways sine, 200 Hz IMU: calm 0-4 s, shaking 4-8 s (y axis), calm again
  auto sine = [](double t, double rms) { return rms * std::sqrt(2.0) * std::sin(2 * M_PI * 40 * t); };
  ShakeGate gate;
  check(gate.at(0) == 1, "no data counts as shaking");
  double loose_after = -1, calm_after = -1;
  for (int i = 0; i < 2800; i++) {
    const double t = 0.005 * i;
    const bool shaking = t >= 4 && t < 8;
    gate.feed(t, shaking ? 0 : sine(t, 0.02), shaking ? sine(t, 0.3) : 0);
    if (i == 300)
      check(gate.at(t) == 1, "loose until calm has been seen for the hold time");
    if (i == 799)
      check(gate.at(t) == 0, "calm after the hold time");
    if (shaking && loose_after < 0 && gate.at(t) >= 1)
      loose_after = t - 4;
    if (t >= 8 && calm_after < 0 && gate.at(t) <= 0)
      calm_after = t - 8;
    if (i == 1000)
      check(gate.at(3.99) == 0, "a query does not see later readings");
  }
  check(loose_after >= 0 && loose_after < 0.1, "shaking counts within 0.1 s");
  check(calm_after > 2.0 && calm_after < 2.5, "calm again only after the hold time");
  check(gate.at(13.995 + 0.2) == 1, "stale readings count as shaking");
  gate.feed(14.5, 0, 0);
  check(gate.at(14.5) == 1, "a hole in the data counts as shaking");
  gate.feed(std::numeric_limits<double>::quiet_NaN(), 0, 0);
  check(gate.at(14.5) == 1, "a non-finite reading counts as shaking");

  NoiseManager n;
  n.sigma_a = 0.01;
  n.sigma_ab = 0.03;
  check(!n.follows_shake() && n.for_shake(0).sigma_a == n.sigma_a && n.for_shake(0).cov_ab() == n.cov_ab(), "off by default");
  n.sigma_a_calm = 0.0025;
  n.sigma_ab_calm = 0.004;
  const NoiseManager calm = n.for_shake(0), shaky = n.for_shake(1);
  check(std::abs(calm.sigma_a - 0.0025) < 1e-12 && std::abs(calm.sigma_ab - 0.004) < 1e-12, "calm values when calm");
  check(std::abs(shaky.sigma_a - 0.01) < 1e-12 && std::abs(shaky.sigma_ab - 0.03) < 1e-12, "normal values when shaking");
  check(calm.cov_ab()(2, 2) == n.cov_ab()(2, 2), "the vertical random walk does not follow the shake");

  std::printf("loose after %.3f s, calm after %.3f s, %d failure(s)\n", loose_after, calm_after, failures);
  return failures;
}
