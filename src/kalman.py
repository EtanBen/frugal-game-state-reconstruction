"""Filtre de Kalman à vitesse constante pour les boîtes (version ByteTrack / DeepSORT).

État  x = [cx, cy, a, h, vcx, vcy, va, vh]   (centre, ratio largeur/hauteur, hauteur, et leurs vitesses)
Mesure z = [cx, cy, a, h]
Les bruits sont proportionnels à la hauteur h : un joueur de 20 px au fond bouge moins en pixels qu'un joueur de 80 px devant.
"""
import numpy as np

STD_POS, STD_VEL = 1 / 20, 1 / 160


def xyxy_to_cxcyah(b):
    x1, y1, x2, y2 = b
    w, h = x2 - x1, y2 - y1
    return np.array([x1 + w / 2, y1 + h / 2, w / h, h])


def cxcyah_to_xyxy(z):
    cx, cy, a, h = z[:4]
    w = a * h
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class KalmanBox:
    def __init__(self, dt=1.0):
        self.F = np.eye(8)
        self.F[:4, 4:] = dt * np.eye(4)   # position += vitesse * dt
        self.H = np.eye(4, 8)             # on observe seulement la position

    def initiate(self, z):
        """Nouvelle piste : vitesse nulle, grande incertitude sur la vitesse."""
        h = z[3]
        std = [2 * STD_POS * h, 2 * STD_POS * h, 1e-2, 2 * STD_POS * h,
               10 * STD_VEL * h, 10 * STD_VEL * h, 1e-5, 10 * STD_VEL * h]
        return np.r_[z, np.zeros(4)], np.diag(np.square(std))

    def predict(self, mean, cov):
        h = mean[3]
        std = [STD_POS * h, STD_POS * h, 1e-2, STD_POS * h,
               STD_VEL * h, STD_VEL * h, 1e-5, STD_VEL * h]
        Q = np.diag(np.square(std))
        return self.F @ mean, self.F @ cov @ self.F.T + Q

    def update(self, mean, cov, z):
        h = mean[3]
        R = np.diag(np.square([STD_POS * h, STD_POS * h, 1e-1, STD_POS * h]))
        S = self.H @ cov @ self.H.T + R             # covariance de l'innovation
        K = np.linalg.solve(S, self.H @ cov).T      # gain = P Hᵀ S⁻¹
        mean = mean + K @ (z - self.H @ mean)
        cov = cov - K @ S @ K.T
        return mean, cov


if __name__ == "__main__":
    # test : un joueur de 30 px qui avance de 3 px/image, détections bruitées, une image sur 5 manquante
    rng = np.random.default_rng(0)
    kf = KalmanBox()
    truth = lambda t: np.array([100 + 3 * t, 500 + 1 * t, 0.4, 30])
    mean, cov = kf.initiate(truth(0))
    for t in range(1, 50):
        mean, cov = kf.predict(mean, cov)
        if t % 5:  # détection disponible
            z = truth(t) + rng.normal(0, [1.5, 1.5, 0.02, 1.5])
            mean, cov = kf.update(mean, cov, z)
    print("vitesse estimée (vx, vy) :", mean[4:6].round(2), " attendu : [3, 1]")
    print("erreur de position (px) :", np.abs(mean[:2] - truth(49)[:2]).round(2))
