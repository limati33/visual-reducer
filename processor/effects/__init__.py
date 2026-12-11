# processor/effects/__init__.py
from .mode_1_poster import apply_poster
from .mode_2_smooth import apply_smooth
from .mode_3_comic import apply_comic
from .mode_4_inkoutline import apply_inkoutline
from .mode_5_grid import apply_grid
from .mode_6_dust import apply_dust
from .mode_7_chalk import apply_chalk
from .mode_8_ascii import apply_ascii
from .mode_9_plastic import apply_plastic
from .mode_10_retrolcd import apply_retrolcd
from .mode_11_vectorize import apply_vectorize
from .mode_12_candle import apply_candle
from .mode_13_hologram import apply_hologram
from .mode_14_watercolor import apply_watercolor
from .mode_15_blueprint import apply_blueprint
from .mode_16_map import apply_map
from .mode_17_mosaic import apply_mosaic
from .mode_18_dream import apply_dream
from .mode_19_pixel import apply_pixel
from .mode_20_fire import apply_fire
from .mode_21_xray import apply_xray
from .mode_22_graph import apply_graph
from .mode_23_vicecity import apply_vicecity
from .mode_24_tvbox import apply_tvbox
from .mode_25_stainedglass import apply_stainedglass
from .mode_26_film import apply_film
from .mode_27_printer import apply_printer
from .mode_28_shadowhatch import apply_shadowhatch
from .mode_29_voronoimosaic import apply_voronoimosaic
from .mode_30_neon import apply_neon
from .mode_31_drift import apply_drift
from .mode_32_underwater import apply_underwater
from .mode_33_gradient import apply_gradient
from .mode_34_ledscreen import apply_ledscreen
from .mode_35_risograph import apply_risograph
from .mode_36_coloredge import apply_coloredge
from .mode_37_wireframe import apply_wireframe
from .mode_38_bufferglitch import apply_bufferglitch
from .mode_39_liquidmetal import apply_liquidmetal
from .mode_40_quadplates import apply_quadplates
from .mode_41_zdepth import apply_zdepth
from .mode_42_solarize import apply_solarize
from .mode_43_engraving import apply_engraving
from .mode_44_stringart import apply_stringart
from .mode_45_emboss import apply_emboss
from .mode_46_bubbles import apply_bubbles
from .mode_47_delaunay import apply_delaunay
from .mode_48_crossstitch import apply_crossstitch
from .mode_49_vectorflat import apply_vectorflat
from .mode_50_refraction import apply_refraction
from .mode_51_isometric import apply_isometric
from .mode_52_flow import apply_flow
from .mode_53_oneline import apply_oneline
from .mode_54_polarmosaic import apply_polarmosaic
from .mode_55_dice import apply_dice
from .mode_56_weave import apply_weave
from .mode_57_jigsaw import apply_jigsaw
from .mode_58_burst import apply_burst
from .mode_59_patchwork import apply_patchwork
from .mode_60_bynumbers import apply_bynumbers

EFFECTS = {
    1: apply_poster,
    2: apply_smooth,
    3: apply_comic,
    4: apply_inkoutline,
    5: apply_grid,
    6: apply_dust,
    7: apply_chalk,
    8: apply_ascii,
    9: apply_plastic,
    10: apply_retrolcd,
    11: apply_vectorize,
    12: apply_candle,
    13: apply_hologram,
    14: apply_watercolor,
    15: apply_blueprint,
    16: apply_map,
    17: apply_mosaic,
    18: apply_dream,
    19: apply_pixel,
    20: apply_fire,
    21: apply_xray,
    22: apply_graph,
    23: apply_vicecity,
    24: apply_tvbox,
    25: apply_stainedglass,
    26: apply_film,
    27: apply_printer,
    28: apply_shadowhatch,
    29: apply_voronoimosaic,
    30: apply_neon,
    31: apply_drift,
    32: apply_underwater,
    33: apply_gradient,
    34: apply_ledscreen,
    35: apply_risograph,
    36: apply_coloredge,
    37: apply_wireframe,
    38: apply_bufferglitch,
    39: apply_liquidmetal,
    40: apply_quadplates,
    41: apply_zdepth,
    42: apply_solarize,
    43: apply_engraving,
    44: apply_stringart,
    45: apply_emboss,
    46: apply_bubbles,
    47: apply_delaunay,
    48: apply_crossstitch,
    49: apply_vectorflat,
    50: apply_refraction,
    51: apply_isometric,
    52: apply_flow,
    53: apply_oneline,
    54: apply_polarmosaic,
    55: apply_dice,
    56: apply_weave,
    57: apply_jigsaw,
    58: apply_burst,
    59: apply_patchwork,
    60: apply_bynumbers
}


def get_effect(mode):
    """Возвращает функцию эффекта по номеру, fallback — оригинал"""
    return EFFECTS.get(mode, lambda img, w, h, out_dir, base_name: img)