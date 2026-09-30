"""WGS-84 jeodezik dönüşümler ve sabit bir referans noktasına oturan yerel NED çerçevesi.

Kalman filtresi derece yerine metre cinsinden çalışır: bir derece enleme göre ~111 km, boylama
göre enleme bağlı bir uzunluktur; bu ölçek değişimi doğrusal filtre varsayımını bozar. Bu yüzden
GNSS ölçümleri (enlem, boylam, irtifa) burada yerel NED (kuzey, doğu, aşağı) metreye çevrilir.

Dönüşümler tam (küre değil elipsoid) hesaplanır: jeodezik -> ECEF -> referansta döndürülmüş NED.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from common.messages import Vec3

WGS84_A_M = 6_378_137.0  # yarı büyük eksen [m]
WGS84_F = 1.0 / 298.257223563  # basıklık
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)  # birinci dışmerkezlik karesi

_MAX_LATITUDE_ITERATIONS = 10
_LATITUDE_TOLERANCE_RAD = 1e-14

Geodetic = tuple[float, float, float]
"""(enlem [derece], boylam [derece], elipsoid üstü yükseklik [m])."""


def _check_geodetic(lat_deg: float, lon_deg: float, alt_m: float) -> None:
    if not all(math.isfinite(v) for v in (lat_deg, lon_deg, alt_m)):
        raise ValueError(f"koordinatlar sonlu olmalı, gelen: {(lat_deg, lon_deg, alt_m)}")
    if not -90.0 <= lat_deg <= 90.0:
        raise ValueError(f"enlem -90..90 olmalı, gelen: {lat_deg}")
    if not -180.0 <= lon_deg <= 180.0:
        raise ValueError(f"boylam -180..180 olmalı, gelen: {lon_deg}")


def geodetic_to_ecef(lat_deg: float, lon_deg: float, alt_m: float) -> Vec3:
    """Jeodezik koordinatı ECEF'e (x, y, z) [m] çevirir."""
    _check_geodetic(lat_deg, lon_deg, alt_m)
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    sin_lat, cos_lat = math.sin(lat), math.cos(lat)
    prime_vertical = WGS84_A_M / math.sqrt(1.0 - WGS84_E2 * sin_lat**2)
    x = (prime_vertical + alt_m) * cos_lat * math.cos(lon)
    y = (prime_vertical + alt_m) * cos_lat * math.sin(lon)
    z = (prime_vertical * (1.0 - WGS84_E2) + alt_m) * sin_lat
    return (x, y, z)


def ecef_to_geodetic(x: float, y: float, z: float) -> Geodetic:
    """ECEF (x, y, z) [m] değerini jeodezik koordinata çevirir.

    Enlem sabit nokta yinelemesiyle bulunur (birkaç adımda yakınsar). Yükseklik formülü
    kutuplarda da kararlıdır: h = p cos(lat) + z sin(lat) - a sqrt(1 - e² sin²(lat)).
    """
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1.0 - WGS84_E2))
    for _ in range(_MAX_LATITUDE_ITERATIONS):
        sin_lat = math.sin(lat)
        prime_vertical = WGS84_A_M / math.sqrt(1.0 - WGS84_E2 * sin_lat**2)
        next_lat = math.atan2(z + WGS84_E2 * prime_vertical * sin_lat, p)
        converged = abs(next_lat - lat) < _LATITUDE_TOLERANCE_RAD
        lat = next_lat
        if converged:
            break
    sin_lat, cos_lat = math.sin(lat), math.cos(lat)
    alt = p * cos_lat + z * sin_lat - WGS84_A_M * math.sqrt(1.0 - WGS84_E2 * sin_lat**2)
    return (math.degrees(lat), math.degrees(lon), alt)


@dataclass(frozen=True, slots=True)
class LocalFrame:
    """Referans noktasına (origin) oturan yerel NED çerçevesi; eksenler yer eksenine sabittir.

    Filtre durumu bu çerçevede tutulur; uçak hareket etse de çerçeve değişmez. Uzaklık
    (n, e, d) [m]: n kuzey, e doğu, d aşağı (irtifa arttıkça d azalır).
    """

    lat_deg: float
    lon_deg: float
    alt_m: float
    _origin_ecef: Vec3 = field(init=False, repr=False, compare=False)
    _trig: tuple[float, float, float, float] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        origin_ecef = geodetic_to_ecef(self.lat_deg, self.lon_deg, self.alt_m)  # girdiyi doğrular
        lat, lon = math.radians(self.lat_deg), math.radians(self.lon_deg)
        trig = (math.sin(lat), math.cos(lat), math.sin(lon), math.cos(lon))
        object.__setattr__(self, "_origin_ecef", origin_ecef)
        object.__setattr__(self, "_trig", trig)

    def to_ned(self, lat_deg: float, lon_deg: float, alt_m: float) -> Vec3:
        """Jeodezik noktanın referansa göre NED konumu [m]."""
        x, y, z = geodetic_to_ecef(lat_deg, lon_deg, alt_m)
        dx, dy, dz = (x - self._origin_ecef[0], y - self._origin_ecef[1], z - self._origin_ecef[2])
        sin_lat, cos_lat, sin_lon, cos_lon = self._trig
        north = -sin_lat * cos_lon * dx - sin_lat * sin_lon * dy + cos_lat * dz
        east = -sin_lon * dx + cos_lon * dy
        down = -cos_lat * cos_lon * dx - cos_lat * sin_lon * dy - sin_lat * dz
        return (north, east, down)

    def to_geodetic(self, ned: Vec3) -> Geodetic:
        """NED konumunu (referansa göre, [m]) jeodezik koordinata çevirir."""
        north, east, down = ned
        sin_lat, cos_lat, sin_lon, cos_lon = self._trig
        dx = -sin_lat * cos_lon * north - sin_lon * east - cos_lat * cos_lon * down
        dy = -sin_lat * sin_lon * north + cos_lon * east - cos_lat * sin_lon * down
        dz = cos_lat * north - sin_lat * down
        ox, oy, oz = self._origin_ecef
        return ecef_to_geodetic(ox + dx, oy + dy, oz + dz)
