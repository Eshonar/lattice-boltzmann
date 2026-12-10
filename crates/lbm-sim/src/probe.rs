//! Interpolation of cell-centred values to points between the cells.

/// Value at `x` of the polynomial through the `points` nodes nearest to `x`.
///
/// `nodes` must be strictly increasing and `values[i]` belongs to `nodes[i]`. The nodes
/// need not be equally spaced, so a wall value half a cell from the first cell centre can
/// be one of them. With fewer nodes than `points` all of them are used.
pub fn interpolate(nodes: &[f64], values: &[f64], x: f64, points: usize) -> f64 {
    assert_eq!(nodes.len(), values.len());
    assert!(!nodes.is_empty() && points >= 1);
    let points = points.min(nodes.len());
    // First node of the window: the window is centred on x and kept inside the array.
    let upper = nodes.partition_point(|n| *n < x);
    let first = upper.saturating_sub(points / 2).min(nodes.len() - points);
    let window = first..first + points;
    let mut sum = 0.0;
    for i in window.clone() {
        let mut weight = 1.0;
        for j in window.clone() {
            if j != i {
                weight *= (x - nodes[j]) / (nodes[i] - nodes[j]);
            }
        }
        sum += weight * values[i];
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_points_reproduce_a_cubic_on_uneven_nodes() {
        // a wall node, cell centres half a cell in, another wall node
        let n = 8;
        let mut nodes = vec![0.0];
        nodes.extend((0..n).map(|i| (i as f64 + 0.5) / n as f64));
        nodes.push(1.0);
        let cubic = |x: f64| 0.3 - 1.2 * x + 2.5 * x * x - 4.0 * x * x * x;
        let values: Vec<f64> = nodes.iter().map(|x| cubic(*x)).collect();
        let mut worst = 0.0f64;
        for k in 0..=64 {
            let x = k as f64 / 64.0;
            worst = worst.max((interpolate(&nodes, &values, x, 4) - cubic(x)).abs());
        }
        let tolerance = 1e-14;
        println!("cubic through 4 uneven nodes: max error {worst:.2e} (tolerance {tolerance:e})");
        assert!(worst < tolerance);
        // at a node the value itself comes back
        assert_eq!(interpolate(&nodes, &values, nodes[3], 4), values[3]);
        // fewer nodes than points
        assert_eq!(interpolate(&[1.0], &[7.0], 3.0, 4), 7.0);
    }
}
