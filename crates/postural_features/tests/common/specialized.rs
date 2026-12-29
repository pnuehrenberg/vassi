//! Features written by hand as plain loops, for tests and benchmarks.

use ndarray::{Array2, Array3};

/// P(t) - P(t-1), of the shape (T, N, 2). The first row is NaN.
pub fn velocity(data: &Array3<f64>, point_indices: &[usize]) -> Array3<f64> {
    let t_len = data.shape()[0];
    let num_points = point_indices.len();
    let mut result = Array3::<f64>::zeros((t_len, num_points, 2));

    for k in 0..num_points {
        result[[0, k, 0]] = f64::NAN;
        result[[0, k, 1]] = f64::NAN;
    }

    for t in 1..t_len {
        for (k, &idx) in point_indices.iter().enumerate() {
            let dx = data[[t, idx, 0]] - data[[t - 1, idx, 0]];
            let dy = data[[t, idx, 1]] - data[[t - 1, idx, 1]];
            result[[t, k, 0]] = dx;
            result[[t, k, 1]] = dy;
        }
    }
    result
}

/// |P(t) - P(t-1)|, of the shape (T, N). The first row is NaN.
pub fn speed(data: &Array3<f64>, point_indices: &[usize]) -> Array2<f64> {
    let t_len = data.shape()[0];
    let num_points = point_indices.len();
    let mut result = Array2::<f64>::zeros((t_len, num_points));

    for k in 0..num_points {
        result[[0, k]] = f64::NAN;
    }

    for t in 1..t_len {
        for (k, &idx) in point_indices.iter().enumerate() {
            let dx = data[[t, idx, 0]] - data[[t - 1, idx, 0]];
            let dy = data[[t, idx, 1]] - data[[t - 1, idx, 1]];
            result[[t, k]] = (dx * dx + dy * dy).sqrt();
        }
    }
    result
}

/// |A(t) - B(t)| of from[i] and to[i]
pub fn distance(data: &Array3<f64>, from_indices: &[usize], to_indices: &[usize]) -> Array2<f64> {
    assert_eq!(from_indices.len(), to_indices.len());
    let t_len = data.shape()[0];
    let num_pairs = from_indices.len();
    let mut result = Array2::<f64>::zeros((t_len, num_pairs));

    for t in 0..t_len {
        for (k, (&from, &to)) in from_indices.iter().zip(to_indices).enumerate() {
            let dx = data[[t, to, 0]] - data[[t, from, 0]];
            let dy = data[[t, to, 1]] - data[[t, from, 1]];
            result[[t, k]] = (dx * dx + dy * dy).sqrt();
        }
    }
    result
}

/// The velocity projected onto an axis: `((vel · axis) / |axis|²) * axis`
///
/// The shape is (T, N, 2), and the first row is NaN. One `axis_from` serves all
/// velocity points, and otherwise there is one for each.
pub fn projected_velocity(
    data: &Array3<f64>,
    velocity_indices: &[usize],
    axis_from_indices: &[usize],
    axis_to_indices: &[usize],
    cross: bool,
) -> Array3<f64> {
    let t_len = data.shape()[0];
    let num_vel = velocity_indices.len();
    let num_axis_to = axis_to_indices.len();
    let broadcast_from = axis_from_indices.len() == 1;

    let num_out = if cross {
        num_vel * num_axis_to
    } else {
        assert!(
            broadcast_from || axis_from_indices.len() == num_vel,
            "axis_from must be length 1 or equal to velocity_indices"
        );
        assert_eq!(
            axis_to_indices.len(),
            num_vel,
            "axis_to must equal velocity_indices length when not using cross"
        );
        num_vel
    };
    let mut result = Array3::<f64>::zeros((t_len, num_out, 2));

    for k in 0..num_out {
        result[[0, k, 0]] = f64::NAN;
        result[[0, k, 1]] = f64::NAN;
    }

    for t in 1..t_len {
        if cross {
            for (vi, &vel_idx) in velocity_indices.iter().enumerate() {
                let vx = data[[t, vel_idx, 0]] - data[[t - 1, vel_idx, 0]];
                let vy = data[[t, vel_idx, 1]] - data[[t - 1, vel_idx, 1]];

                let from_idx = if broadcast_from {
                    axis_from_indices[0]
                } else {
                    axis_from_indices[vi]
                };

                for (ti, &to_idx) in axis_to_indices.iter().enumerate() {
                    let ax = data[[t, to_idx, 0]] - data[[t, from_idx, 0]];
                    let ay = data[[t, to_idx, 1]] - data[[t, from_idx, 1]];
                    let dot = vx * ax + vy * ay;
                    let axis_len_sq = ax * ax + ay * ay;
                    let scale = dot / axis_len_sq;
                    let out_idx = vi * num_axis_to + ti;
                    result[[t, out_idx, 0]] = scale * ax;
                    result[[t, out_idx, 1]] = scale * ay;
                }
            }
        } else {
            for (k, &vel_idx) in velocity_indices.iter().enumerate() {
                let vx = data[[t, vel_idx, 0]] - data[[t - 1, vel_idx, 0]];
                let vy = data[[t, vel_idx, 1]] - data[[t - 1, vel_idx, 1]];

                let from_idx = if broadcast_from {
                    axis_from_indices[0]
                } else {
                    axis_from_indices[k]
                };
                let to_idx = axis_to_indices[k];

                let ax = data[[t, to_idx, 0]] - data[[t, from_idx, 0]];
                let ay = data[[t, to_idx, 1]] - data[[t, from_idx, 1]];
                let dot = vx * ax + vy * ay;
                let axis_len_sq = ax * ax + ay * ay;
                let scale = dot / axis_len_sq;
                result[[t, k, 0]] = scale * ax;
                result[[t, k, 1]] = scale * ay;
            }
        }
    }
    result
}

/// Signed angle from `(ax, ay)` to `(bx, by)`: atan2(cross, dot), and 0.0
/// where either vector has zero length. Both products are then zero with
/// signs taken from the other vector, and atan2 would read those signs.
fn signed_angle(ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let cross = ax * by - ay * bx;
    let dot = ax * bx + ay * by;
    if cross == 0.0 && dot == 0.0 {
        0.0
    } else {
        cross.atan2(dot)
    }
}

/// The angle from seg1[i] to seg2[i], where a segment is (from, to)
pub fn posture_angle(
    data: &Array3<f64>,
    seg1: &[(usize, usize)],
    seg2: &[(usize, usize)],
) -> Array2<f64> {
    assert_eq!(seg1.len(), seg2.len());
    let t_len = data.shape()[0];
    let num_pairs = seg1.len();
    let mut result = Array2::<f64>::zeros((t_len, num_pairs));

    for t in 0..t_len {
        for (k, (&(a1, b1), &(a2, b2))) in seg1.iter().zip(seg2).enumerate() {
            let v1x = data[[t, b1, 0]] - data[[t, a1, 0]];
            let v1y = data[[t, b1, 1]] - data[[t, a1, 1]];
            let v2x = data[[t, b2, 0]] - data[[t, a2, 0]];
            let v2y = data[[t, b2, 1]] - data[[t, a2, 1]];
            result[[t, k]] = signed_angle(v1x, v1y, v2x, v2y);
        }
    }
    result
}

/// The angle from each axis at t-1 to the same axis at t, of the shape (T, N).
/// The first row is NaN. An axis is (from, to).
pub fn orientation_change(data: &Array3<f64>, axis_pairs: &[(usize, usize)]) -> Array2<f64> {
    let t_len = data.shape()[0];
    let num_axes = axis_pairs.len();
    let mut result = Array2::<f64>::zeros((t_len, num_axes));

    for k in 0..num_axes {
        result[[0, k]] = f64::NAN;
    }

    for t in 1..t_len {
        for (k, &(from, to)) in axis_pairs.iter().enumerate() {
            let ax0 = data[[t - 1, to, 0]] - data[[t - 1, from, 0]];
            let ay0 = data[[t - 1, to, 1]] - data[[t - 1, from, 1]];
            let ax1 = data[[t, to, 0]] - data[[t, from, 0]];
            let ay1 = data[[t, to, 1]] - data[[t, from, 1]];
            result[[t, k]] = signed_angle(ax0, ay0, ax1, ay1);
        }
    }
    result
}

/// The angle from an axis to the direction from `focal_point` to each target
pub fn target_angle(
    data: &Array3<f64>,
    axis_from: usize,
    axis_to: usize,
    focal_point: usize,
    target_indices: &[usize],
) -> Array2<f64> {
    let t_len = data.shape()[0];
    let num_targets = target_indices.len();
    let mut result = Array2::<f64>::zeros((t_len, num_targets));

    for t in 0..t_len {
        let ax = data[[t, axis_to, 0]] - data[[t, axis_from, 0]];
        let ay = data[[t, axis_to, 1]] - data[[t, axis_from, 1]];

        for (k, &tgt_idx) in target_indices.iter().enumerate() {
            let dx = data[[t, tgt_idx, 0]] - data[[t, focal_point, 0]];
            let dy = data[[t, tgt_idx, 1]] - data[[t, focal_point, 1]];
            result[[t, k]] = signed_angle(ax, ay, dx, dy);
        }
    }
    result
}
