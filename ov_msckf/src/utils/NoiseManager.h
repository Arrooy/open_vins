/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 * Copyright (C) 2018-2023 Patrick Geneva
 * Copyright (C) 2018-2023 Guoquan Huang
 * Copyright (C) 2018-2023 OpenVINS Contributors
 * Copyright (C) 2018-2019 Kevin Eckenhoff
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#ifndef OV_MSCKF_NOISEMANAGER_H
#define OV_MSCKF_NOISEMANAGER_H

#include <math.h>

#include <Eigen/Eigen>

#include "utils/print.h"

namespace ov_msckf {

/**
 * @brief Struct of our imu noise parameters
 */
struct NoiseManager {

  /// Gyroscope white noise (rad/s/sqrt(hz))
  double sigma_w = 1.6968e-04;

  /// Gyroscope white noise covariance
  double sigma_w_2 = pow(1.6968e-04, 2);

  /// Gyroscope random walk (rad/s^2/sqrt(hz))
  double sigma_wb = 1.9393e-05;

  /// Gyroscope random walk covariance
  double sigma_wb_2 = pow(1.9393e-05, 2);

  /// Accelerometer white noise (m/s^2/sqrt(hz))
  double sigma_a = 2.0000e-3;

  /// Accelerometer white noise covariance
  double sigma_a_2 = pow(2.0000e-3, 2);

  /// Accelerometer random walk (m/s^3/sqrt(hz))
  double sigma_ab = 3.0000e-03;

  /// Accelerometer random walk covariance
  double sigma_ab_2 = pow(3.0000e-03, 2);

  /// Accelerometer random walk of the IMU z axis; negative = same as sigma_ab. A multirotor's thrust shifts the reading along this axis
  /// at spin-up, so it can need a much looser bias than x and y.
  double sigma_ab_z = -1.0;

  /// Accelerometer noise and x/y random walk to use while the IMU is not shaking (see ShakeGate.h); negative = feature off, always use
  /// sigma_a and sigma_ab. The z random walk does not change. Only the state propagation uses these, the zero velocity check does not.
  double sigma_a_calm = -1.0;
  double sigma_ab_calm = -1.0;

  /// Sideways shake (m/s^2) from which sigma_a and sigma_ab apply in full
  double shake_limit = 0.10;

  bool follows_shake() const { return sigma_a_calm > 0.0 && sigma_ab_calm > 0.0; }

  /// These noises for a shake level of 0 (calm) to 1 (shaking), blended on a log scale
  NoiseManager for_shake(double level) const {
    NoiseManager out = *this;
    if (follows_shake()) {
      out.sigma_ab_z = (sigma_ab_z < 0.0) ? sigma_ab : sigma_ab_z;
      out.sigma_a = sigma_a_calm * std::pow(sigma_a / sigma_a_calm, level);
      out.sigma_ab = sigma_ab_calm * std::pow(sigma_ab / sigma_ab_calm, level);
      out.sigma_a_2 = out.sigma_a * out.sigma_a;
      out.sigma_ab_2 = out.sigma_ab * out.sigma_ab;
    }
    return out;
  }

  /// Accelerometer random walk covariance per axis
  Eigen::Matrix3d cov_ab() const {
    const double z = (sigma_ab_z < 0.0) ? sigma_ab : sigma_ab_z;
    return Eigen::Vector3d(sigma_ab * sigma_ab, sigma_ab * sigma_ab, z * z).asDiagonal();
  }

  /// Nice print function of what parameters we have loaded
  void print() {
    PRINT_DEBUG("  - gyroscope_noise_density: %.6f\n", sigma_w);
    PRINT_DEBUG("  - accelerometer_noise_density: %.5f\n", sigma_a);
    PRINT_DEBUG("  - gyroscope_random_walk: %.7f\n", sigma_wb);
    PRINT_DEBUG("  - accelerometer_random_walk: %.6f (z: %.6f)\n", sigma_ab, std::sqrt(cov_ab()(2, 2)));
    if (follows_shake()) {
      PRINT_INFO("  - while calm: accelerometer_noise_density %.6f, accelerometer_random_walk %.6f (shake limit %.3f m/s^2)\n", sigma_a_calm,
                 sigma_ab_calm, shake_limit);
    }
  }
};

} // namespace ov_msckf

#endif // OV_MSCKF_NOISEMANAGER_H