"""ITRF(今期) → 測地成果(元期) 変換：セミ・ダイナミック補正 ＋ llh↔ECEF(GRS80)。

PPP が出す ITRF 今期の緯度経度楕円体高を、GSI のセミ・ダイナミック補正パラメータで
元期（測地成果2011／2024 の水平座標系）へ戻し、F9P Fixed 用に ECEF へ変換する。

変換そのものは jgdtrans（SemiDynaEXE の .par を読む純Pythonライブラリ、GSI 照合済み、
検証付き backward）に委譲し、ここでは「読み込み・キャッシュ・ECEF 変換・方針メモ」だけを持つ。

━━━ 重要メモ（par ファイルの扱い）━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- GSI の SemiDyna????.par は **測量成果**。GSI 明記で「使用時は測量法第30条に基づき
  国土地理院長の承認申請が必要」。商用利用/再配布の可否は明記なし。
  → **この repo／Docker イメージには同梱しない。** 運用者が GSI から入手し、承認要否を
     判断の上、所定パスに設置する（農業/私的利用が第30条スコープ外かは要確認）。
- par は **年1回（毎年4/1前後）更新**・各版1年有効。運用者が年次で差し替える。
- 設置パス: 環境変数 MRTK_SEMIDYNA_PAR（ファイル）優先、無ければ
  /opt/mrtklib/corrections/semidyna/ 内の最新 SemiDyna*.par。両方無ければ None＝
  補正はスキップ（ITRF 今期のまま返す）。
- フレーム: SemiDyna backward は GSI 公認の今期→元期。ITRF 実現(2008/2014/2020)差は
  数mm–cm で par 更新が吸収＝kit(cm級)では本変換単独で実用十分。sub-cm 厳密化が要れば
  前段に POS2JGD(ITRF2014) を足す（jgdtrans 対応）。標高(ジオイド GSIGEO2024)は別口。
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import math
import os
from pathlib import Path
from typing import Optional

# GRS80
_A = 6378137.0
_F = 1.0 / 298.257222101
_E2 = _F * (2.0 - _F)

_DEFAULT_PAR_DIR = Path("/opt/mrtklib/corrections/semidyna")

# Loaded jgdtrans Transformer cache, keyed by (path, mtime_ns).
_tf_cache: dict[tuple[str, int], object] = {}


def resolve_par_path() -> Optional[str]:
    """Locate the operator-provided SemiDyna par file (NOT bundled; see memo).

    MRTK_SEMIDYNA_PAR (a file) wins; otherwise the newest SemiDyna*.par in
    /opt/mrtklib/corrections/semidyna. Returns None if none is present.
    """
    env = os.environ.get("MRTK_SEMIDYNA_PAR", "").strip()
    if env and Path(env).is_file():
        return env
    if _DEFAULT_PAR_DIR.is_dir():
        cands = sorted(_DEFAULT_PAR_DIR.glob("SemiDyna*.par"))
        if cands:
            return str(cands[-1])  # newest by name (SemiDyna2026 > 2025 > ...)
    return None


def _transformer(par_path: str):
    st = os.stat(par_path)
    key = (par_path, st.st_mtime_ns)
    tf = _tf_cache.get(key)
    if tf is None:
        import jgdtrans  # lazy: keep llh/ecef usable without the dependency present
        # GSI の par はヘッダーが Shift_JIS（値の行は ASCII だけ）。ヘッダーは使わない
        # ので、読めない文字があっても止めない。
        with open(par_path, encoding="cp932", errors="replace") as fp:
            tf = jgdtrans.load(fp, format="SemiDynaEXE")
        _tf_cache.clear()
        _tf_cache[key] = tf
    return tf


def to_genki(lat: float, lon: float, h: float, par_path: str) -> tuple[float, float, float]:
    """今期(ITRF) → 元期(測地成果) の緯度経度楕円体高（十進度, m）。

    jgdtrans の検証付き backward（backward_compat）を使う。
    """
    tf = _transformer(par_path)
    p = tf.backward_compat(lat, lon, h)
    return (p.latitude, p.longitude, p.altitude)


def llh_to_ecef(lat_deg: float, lon_deg: float, h: float) -> tuple[float, float, float]:
    """測地座標(GRS80, 十進度, m) → ECEF(m)。F9P の Fixed(TMODE3=2) 投入用。"""
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat = math.sin(lat)
    n = _A / math.sqrt(1.0 - _E2 * sin_lat * sin_lat)
    x = (n + h) * math.cos(lat) * math.cos(lon)
    y = (n + h) * math.cos(lat) * math.sin(lon)
    z = (n * (1.0 - _E2) + h) * sin_lat
    return (x, y, z)


def ecef_to_llh(x: float, y: float, z: float) -> tuple[float, float, float]:
    """ECEF(m) → 測地座標(GRS80, 十進度, m)。Bowring の閉形式。"""
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    if p == 0.0:  # pole
        lat = math.copysign(math.pi / 2.0, z)
        return (math.degrees(lat), math.degrees(lon), abs(z) - _A * math.sqrt(1.0 - _E2))
    b = _A * math.sqrt(1.0 - _E2)
    ep2 = (_A * _A - b * b) / (b * b)
    theta = math.atan2(z * _A, p * b)
    lat = math.atan2(
        z + ep2 * b * math.sin(theta) ** 3,
        p - _E2 * _A * math.cos(theta) ** 3,
    )
    n = _A / math.sqrt(1.0 - _E2 * math.sin(lat) ** 2)
    h = p / math.cos(lat) - n
    return (math.degrees(lat), math.degrees(lon), h)
