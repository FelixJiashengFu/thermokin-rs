//! Dense LU factorisation with partial pivoting (row-major storage).

#[derive(Clone, Debug)]
pub struct Lu {
    n: usize,
    a: Vec<f64>,
    piv: Vec<usize>,
}

impl Lu {
    /// Factorise the `n x n` row-major matrix `a`. Returns `None` if singular.
    pub fn factor(mut a: Vec<f64>, n: usize) -> Option<Lu> {
        assert_eq!(a.len(), n * n);
        let mut piv = vec![0usize; n];
        for k in 0..n {
            let mut p = k;
            let mut maxv = a[k * n + k].abs();
            for i in (k + 1)..n {
                let v = a[i * n + k].abs();
                if v > maxv { maxv = v; p = i; }
            }
            piv[k] = p;
            if maxv == 0.0 || !maxv.is_finite() { return None; }
            if p != k { for j in 0..n { a.swap(k * n + j, p * n + j); } }
            let inv = 1.0 / a[k * n + k];
            for i in (k + 1)..n {
                let lik = a[i * n + k] * inv;
                a[i * n + k] = lik;
                if lik != 0.0 {
                    let (top, bottom) = a.split_at_mut(i * n);
                    let rowk = &top[k * n..k * n + n];
                    let rowi = &mut bottom[..n];
                    for j in (k + 1)..n { rowi[j] -= lik * rowk[j]; }
                }
            }
        }
        Some(Lu { n, a, piv })
    }

    /// Solve `A x = b` in place.
    pub fn solve(&self, b: &mut [f64]) {
        let n = self.n;
        for k in 0..n { let p = self.piv[k]; if p != k { b.swap(k, p); } }
        for i in 0..n {
            let mut s = b[i];
            let row = &self.a[i * n..i * n + i];
            for (j, l) in row.iter().enumerate() { s -= l * b[j]; }
            b[i] = s;
        }
        for i in (0..n).rev() {
            let mut s = b[i];
            for j in (i + 1)..n { s -= self.a[i * n + j] * b[j]; }
            b[i] = s / self.a[i * n + i];
        }
    }
}

/// Convenience: solve a dense system once.
pub fn solve(a: Vec<f64>, n: usize, b: &mut [f64]) -> bool {
    match Lu::factor(a, n) { Some(lu) => { lu.solve(b); true } None => false }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn solve3() {
        let a = vec![2.0, 1.0, 1.0, 4.0, -6.0, 0.0, -2.0, 7.0, 2.0];
        let mut b = vec![5.0, -2.0, 9.0];
        assert!(solve(a, 3, &mut b));
        for (x, e) in b.iter().zip([1.0, 1.0, 2.0]) { assert!((x - e).abs() < 1e-12); }
    }
}
