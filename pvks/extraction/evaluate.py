#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
钙钛矿太阳能电池信息提取准确性评估脚本

功能：
- 将 LLM 提取的 JSON 冠军器件数据与 CSV 标准数据库进行模糊匹配
- 对每篇论文，在 CSV 中找到得分最高的匹配行
- 输出详细的匹配结果和汇总统计

作者: AI Assistant
日期: 2026-01-23
"""

import os
import re
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union, Set
from dataclasses import dataclass, field

import pandas as pd
import numpy as np

# ============================================================================
# 配置与常量
# ============================================================================

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# JSON 路径 -> CSV 列名映射 (路径相对于 merged_result)
FIELD_MAPPING = {
    # 性能参数 (champion_device_params 直接在 merged_result 顶层)
    "champion_device_params.PCE_percent": "JV_reverse_scan_PCE",
    "champion_device_params.Voc_V": "JV_reverse_scan_Voc",
    "champion_device_params.Jsc_mA_cm2": "JV_reverse_scan_Jsc",
    "champion_device_params.FF_percent": "JV_reverse_scan_FF",
    # 材料
    "materials.absorber_composition": "Perovskite_composition_long_form",
    "materials.htl_material": "HTL_stack_sequence",
    "materials.etl_material": "ETL_stack_sequence",
    "materials.electrode_material": "Backcontact_stack_sequence",
    # 器件结构
    "architecture": "Cell_architecture",
    # 工艺
    "fabrication.deposition_method": "Perovskite_deposition_procedure",
}

# 字段分类
NUMERIC_FIELDS = ["PCE_percent", "Voc_V", "Jsc_mA_cm2", "FF_percent"]
MATERIAL_FIELDS = ["absorber_composition", "htl_material", "etl_material", "electrode_material"]
TEXT_FIELDS = ["architecture"]

# 材料别名字典（用于标准化材料名称）
MATERIAL_ALIASES = {
    # 有机阳离子别名
    "MA": ["CH3NH3", "Methylammonium", "methylammonium"],
    "FA": ["HC(NH2)2", "CH5N2", "CH(NH2)2", "Formamidinium", "formamidinium", "FAHC"],
    "Cs": ["Cesium", "cesium", "Caesium"],
    "Rb": ["Rubidium", "rubidium"],
    # 卤素别名
    "I": ["Iodide", "iodide"],
    "Br": ["Bromide", "bromide"],
    "Cl": ["Chloride", "chloride"],
    # 钙钛矿组分别名 (吸光层)
    "MAPbI3": ["CH3NH3PbI3", "MAPI", "MAPbI3-xClx", "CH3NH3PbI3-xClx",
               "MAPbI3Clx", "CH3NH3PbI_xCl_3-x"],
    "FAPbI3": ["HC(NH2)2PbI3", "FAPI"],
    "CsPbI3": ["Cesium lead iodide"],
    "CsSnI3": ["Cesium tin iodide"],
    # HTL 材料别名
    "Spiro-OMeTAD": ["Spiro", "spiro-ometad", "spiro-MeOTAD", "Spiro-MeOTAD",
                     "2,2',7,7'-tetrakis", "spiro-OMeTAD"],
    "PTAA": ["Poly(triaryl amine)", "poly(triarylamine)"],
    "PEDOT:PSS": ["PEDOT", "pedot:pss", "pedot"],
    "NiO": ["NiOx", "NiO_x", "NiO x", "Nickel oxide", "nickel oxide", "NiO-c"],
    "CuSCN": ["Copper thiocyanate"],
    "CuO": ["CuOx", "Cu2O", "CuO-Cu2O", "Copper oxide"],
    # ETL 材料别名
    "TiO2": ["Titanium dioxide", "titanium dioxide", "titania", "Titania",
             "TiO2-c", "TiO2-mp", "TiO2 nanorods", "mesoporous TiO2"],
    "SnO2": ["Tin oxide", "tin oxide", "Tin dioxide", "SnO2-c", "SnO2-np", "SnO_x", "SnO x"],
    "ZnO": ["Zinc oxide", "zinc oxide", "ZnO-np"],
    "PCBM": ["[6,6]-phenyl-C61-butyric acid methyl ester", "PC61BM", "PC60BM",
             "PCBM-60", "PCBM-70", "PC71BM", "PCBM-C70"],
    "C60": ["Fullerene", "fullerene"],
    # 电极别名
    "Ag": ["Silver", "silver"],
    "Au": ["Gold", "gold"],
    "Al": ["Aluminum", "aluminum", "Aluminium"],
    "Carbon": ["carbon", "Candle soot", "candle soot", "Carbon-QDs"],
}

# 钙钛矿组分中的阳离子标识符（用于组分元素匹配）
_PEROVSKITE_CATIONS = {"ma", "fa", "cs", "rb", "gu", "ga", "pea", "ba"}
_PEROVSKITE_METALS = {"pb", "sn", "bi", "ge"}
_PEROVSKITE_ANIONS = {"i", "br", "cl"}

# 架构名称标准化映射
ARCHITECTURE_ALIASES = {
    "nip": ["n-i-p", "n_i_p", "normal", "regular", "mesoscopic nip", "planar nip"],
    "pin": ["p-i-n", "p_i_n", "inverted", "inverted planar", "inverted mesoscopic"],
}

# 沉积方法同义词 (核心方法 → 变体列表)
DEPOSITION_SYNONYMS = {
    "spin-coating": [
        "spin coating", "spin-coated", "spin coated", "spincoating",
        "antisolvent spin-coating", "anti-solvent spin-coating",
        "one-step spin-coating", "one step spin coating",
        "two-step spin-coating", "two step spin coating",
        "multi-cycle spin-coating", "multi-cycle coating",
        "sequential spin-coating", "spin-coating with antisolvent",
        "anti-solvent-assisted one-step spin-coating",
        "solution deposition", "solution casting", "solvent engineering",
    ],
    "evaporation": [
        "thermal evaporation", "vacuum evaporation", "co-evaporation",
        "vapor deposition", "dual-source vapor deposition",
        "evaporation-assisted solution", "flash evaporation",
    ],
    "doctor-blading": [
        "doctor blading", "blade coating", "blade-coating",
    ],
    "slot-die": [
        "slot-die coating", "slot die coating",
    ],
    "spray-coating": [
        "spray coating", "spray-coated", "electrospraying",
    ],
    "dip-coating": [
        "dip coating", "dip-coated", "soaking",
        "chemical bath deposition", "cbd",
    ],
    "inkjet-printing": [
        "inkjet printing", "inkjet-printed",
    ],
    "screen-printing": [
        "screen printing", "screen-printed",
    ],
    "sputtering": [
        "sputter", "sputtered", "rf sputtering",
    ],
    "ald": [
        "atomic layer deposition",
    ],
}

# 数值匹配的相对误差容忍度
NUMERIC_TOLERANCE = 0.05  # 5%


# ============================================================================
# 数据类定义
# ============================================================================

@dataclass
class MatchResult:
    """单个字段的匹配结果"""
    field_name: str
    pred_value: Optional[str]
    gt_value: Optional[str]
    is_match: bool
    is_skipped: bool = False  # 如果 GT 为空则跳过
    match_reason: str = ""


@dataclass
class RowMatchResult:
    """单行的匹配结果"""
    row_index: int
    field_results: Dict[str, MatchResult] = field(default_factory=dict)
    score: float = 0.0
    matched_count: int = 0
    total_evaluated: int = 0


@dataclass
class DocumentResult:
    """单篇论文的评估结果"""
    doi: str
    has_gt_data: bool
    best_match: Optional[RowMatchResult] = None
    error_message: str = ""


# ============================================================================
# 工具函数
# ============================================================================

def normalize_doi(doi_str: str) -> str:
    """
    标准化 DOI 字符串，用于匹配
    - 移除 URL 前缀
    - 移除尾部垃圾 (Cite, Received, and 等 — DOI CSV 中常见)
    - 转小写
    """
    if not doi_str:
        return ""
    
    prefixes = ["https://doi.org/", "http://doi.org/", "doi.org/", "doi:"]
    doi = doi_str.strip()
    for prefix in prefixes:
        if doi.lower().startswith(prefix.lower()):
            doi = doi[len(prefix):]
            break
    
    # 清除 DOI CSV 中常见的尾部垃圾字符串
    doi = re.sub(r"(?i)(cite|received|and)\s*$", "", doi)
    
    return doi.strip().lower()


def extract_doi_from_filename(filename: str) -> str:
    """从文件名中提取 DOI"""
    # 移除 .json 后缀
    name = Path(filename).stem
    # 将下划线替换回斜杠（DOI 中的斜杠在文件名中通常变成下划线）
    # 但要小心，有些 DOI 本身就有下划线
    # 常见模式: 10.1038_s41560-019-0435-1 -> 10.1038/s41560-019-0435-1
    # 只替换第一个下划线（10.xxxx_ 后面的部分）
    if name.startswith("10.") and "_" in name:
        parts = name.split("_", 1)
        if len(parts) == 2:
            return f"{parts[0]}/{parts[1]}"
    return name


def get_nested_value(data: Dict, path: str) -> Optional[str]:
    """
    从嵌套字典中根据路径提取值
    例如: path="champion_device_params.PCE_percent"
    将字符串 "null" 视为 None
    """
    keys = path.split(".")
    current = data
    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return None
    
    if current is None:
        return None
    s = str(current).strip()
    if not s or s.lower() in ("null", "none", "n/a", ""):
        return None
    return s


def extract_number(value: str) -> Optional[float]:
    """
    从字符串中提取数值
    支持: "23.5", "23.5%", "约23.5", "~23.5", "23.5 ± 0.5" 等
    """
    if value is None:
        return None
    
    value = str(value).strip()
    if not value or value.lower() in ["nan", "none", "null", ""]:
        return None
    
    # 移除百分号和常见前后缀
    value = re.sub(r"[%％]", "", value)
    value = re.sub(r"^[约~≈≥≤><±]", "", value)
    value = re.sub(r"\s*±.*$", "", value)  # 移除误差项
    value = re.sub(r"\s*\+/-.*$", "", value)
    
    # 提取第一个数字（包括小数）
    match = re.search(r"[-+]?\d*\.?\d+", value)
    if match:
        try:
            return float(match.group())
        except ValueError:
            return None
    return None


def normalize_text(text: str) -> str:
    """
    标准化文本用于匹配
    - 转小写
    - 移除标点和多余空格
    """
    if not text:
        return ""
    text = str(text).lower().strip()
    # 保留字母、数字和基本分隔符
    text = re.sub(r"[^\w\s\-:]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def expand_material_aliases(text: str) -> List[str]:
    """
    将材料名称扩展为所有可能的别名形式
    返回原始文本加上所有可能的变体
    """
    if not text:
        return []
    
    variants = [text.lower()]
    text_lower = text.lower()
    
    # 检查是否包含别名，如果是则添加标准形式
    for standard, aliases in MATERIAL_ALIASES.items():
        standard_lower = standard.lower()
        # 如果文本包含标准形式，添加所有别名
        if standard_lower in text_lower:
            for alias in aliases:
                variants.append(text_lower.replace(standard_lower, alias.lower()))
        # 如果文本包含别名，添加标准形式
        for alias in aliases:
            alias_lower = alias.lower()
            if alias_lower in text_lower:
                variants.append(text_lower.replace(alias_lower, standard_lower))
    
    return list(set(variants))


def auto_scale_number(
    pred: float, gt: float, field_name_hint: str = ""
) -> Tuple[float, float]:
    """
    自动修正量级差异，支持字段特定的转换规则。

    field_name_hint 特殊处理:
      - FF_percent: pred=75 vs gt=0.75 → 百分比↔小数 (×100)
      - Voc_V:     pred=1120 vs gt=1.12 → mV→V (÷1000)
    通用处理:
      - ~100× 差异 → 百分比 vs 小数
      - ~10× 差异 → 量级偏差
    """
    if pred == 0 or gt == 0:
        return pred, gt

    ratio = pred / gt

    # --- 字段特定转换 ---
    if field_name_hint == "FF_percent":
        # FF: pred 为百分比 (如 75), gt 为小数 (如 0.75)
        if 50 < ratio < 200 and gt < 1.0 and pred > 1.0:
            return pred / 100.0, gt
        if 0.005 < ratio < 0.02 and pred < 1.0 and gt > 1.0:
            return pred, gt / 100.0

    if field_name_hint == "Voc_V":
        # Voc: pred 为 mV (如 1120), gt 为 V (如 1.12)
        if 800 < ratio < 1200:
            return pred / 1000.0, gt
        if 0.0008 < ratio < 0.0012:
            return pred, gt / 1000.0

    # --- 通用量级修正 ---
    # ~100倍差异（百分比 vs 小数）
    if 90 < ratio < 110:
        return pred, gt * 100
    elif 0.009 < ratio < 0.011:
        return pred * 100, gt

    # ~10倍差异
    if 9 < ratio < 11:
        return pred, gt * 10
    elif 0.09 < ratio < 0.11:
        return pred * 10, gt

    # ~1000倍差异 (mV vs V 泛化)
    if 900 < ratio < 1100:
        return pred / 1000.0, gt
    elif 0.0009 < ratio < 0.0011:
        return pred, gt / 1000.0

    return pred, gt


# ============================================================================
# 匹配函数
# ============================================================================

def match_numeric_field(
    pred_value: Optional[str],
    gt_value: Any,
    tolerance: float = NUMERIC_TOLERANCE,
    field_name_hint: str = "",
) -> MatchResult:
    """
    匹配数值字段
    - 提取数字
    - 自动量级修正 (含字段特定转换: FF 百分比↔小数, Voc mV→V)
    - 允许 ±tolerance 的相对误差
    """
    field_name = "numeric"
    
    gt_str = str(gt_value) if pd.notna(gt_value) else None
    if gt_str is None or gt_str.strip() == "" or gt_str.lower() == "nan":
        return MatchResult(
            field_name=field_name,
            pred_value=pred_value,
            gt_value=None,
            is_match=False,
            is_skipped=True,
            match_reason="GT is empty, skipped"
        )
    
    if pred_value is None or pred_value.strip() == "":
        return MatchResult(
            field_name=field_name,
            pred_value=None,
            gt_value=gt_str,
            is_match=False,
            is_skipped=False,
            match_reason="Prediction is empty"
        )
    
    pred_num = extract_number(pred_value)
    gt_num = extract_number(gt_str)
    
    if pred_num is None:
        return MatchResult(
            field_name=field_name,
            pred_value=pred_value,
            gt_value=gt_str,
            is_match=False,
            match_reason=f"Cannot extract number from prediction: {pred_value}"
        )
    
    if gt_num is None:
        return MatchResult(
            field_name=field_name,
            pred_value=pred_value,
            gt_value=gt_str,
            is_match=False,
            is_skipped=True,
            match_reason=f"Cannot extract number from GT: {gt_str}"
        )
    
    # 自动量级修正 (传入字段名以支持 FF/Voc 特殊转换)
    pred_scaled, gt_scaled = auto_scale_number(pred_num, gt_num, field_name_hint)
    
    if gt_scaled == 0:
        is_match = (pred_scaled == 0)
        rel_error = 0 if is_match else float("inf")
    else:
        rel_error = abs(pred_scaled - gt_scaled) / abs(gt_scaled)
        is_match = rel_error <= tolerance
    
    return MatchResult(
        field_name=field_name,
        pred_value=pred_value,
        gt_value=gt_str,
        is_match=is_match,
        match_reason=f"pred={pred_scaled:.4f}, gt={gt_scaled:.4f}, rel_err={rel_error:.2%}"
    )


def match_text_field(pred_value: Optional[str], gt_value: Any) -> MatchResult:
    """
    匹配文本字段（如 deposition_method）
    - 标准化文本
    - 包含匹配
    """
    field_name = "text"
    
    gt_str = str(gt_value) if pd.notna(gt_value) else None
    if gt_str is None or gt_str.strip() == "" or gt_str.lower() == "nan":
        return MatchResult(
            field_name=field_name,
            pred_value=pred_value,
            gt_value=None,
            is_match=False,
            is_skipped=True,
            match_reason="GT is empty, skipped"
        )
    
    if pred_value is None or pred_value.strip() == "":
        return MatchResult(
            field_name=field_name,
            pred_value=None,
            gt_value=gt_str,
            is_match=False,
            match_reason="Prediction is empty"
        )
    
    # 标准化
    pred_norm = normalize_text(pred_value)
    gt_norm = normalize_text(gt_str)
    
    # 包含匹配（任一方向）
    is_match = pred_norm in gt_norm or gt_norm in pred_norm
    
    # 额外检查：关键词匹配
    if not is_match:
        pred_words = set(pred_norm.split())
        gt_words = set(gt_norm.split())
        # 如果主要词汇有交集
        common = pred_words & gt_words
        if common and len(common) >= min(len(pred_words), len(gt_words)) * 0.5:
            is_match = True
    
    return MatchResult(
        field_name=field_name,
        pred_value=pred_value,
        gt_value=gt_str,
        is_match=is_match,
        match_reason=f"Contains match: pred_norm='{pred_norm}', gt_norm='{gt_norm}'"
    )


def _extract_core_materials(stack_str: str) -> List[str]:
    """从材料栈字符串中提取核心材料名称列表。

    GT 格式如 "TiO2-c | TiO2-mp"  → ["tio2"]
              "PCBM-60 | C60 | BCP" → ["pcbm", "c60", "bcp"]
    去除 -c, -mp, -np, -QDs 等后缀标注。
    """
    parts = re.split(r"\s*\|\s*", stack_str)
    cores: List[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # 去除常见后缀标注: -c, -mp, -np, -QDs, -60, -70, -nanoparticles, -nanorods
        core = re.sub(
            r"[-_]\s*(?:c|mp|np|QDs|nanoparticles?|nanorods?|60|61|70|71)\b",
            "", p, flags=re.IGNORECASE,
        )
        core = core.strip().lower()
        if core and core not in cores:
            cores.append(core)
    return cores


def _extract_cation_set(formula: str) -> Set[str]:
    """从钙钛矿化学式中提取阳离子标识符集合。

    "Cs0.05FA0.827MA0.123PbBr0.369I2.631" → {"cs", "fa", "ma"}
    "MAPbI3" → {"ma"}
    """
    f = formula.lower()
    # 常见组分识别
    cations: Set[str] = set()
    for c in _PEROVSKITE_CATIONS:
        if c in f:
            cations.add(c)
    # CH3NH3 = MA
    if "ch3nh3" in f and "ma" not in cations:
        cations.add("ma")
    if "hc(nh2)2" in f and "fa" not in cations:
        cations.add("fa")
    return cations


def match_material_field(
    pred_value: Optional[str], gt_value: Any, field_name_hint: str = ""
) -> MatchResult:
    """
    匹配材料字段
    - 别名替换 + 双向包含匹配
    - 材料栈核心匹配 (忽略 -c/-mp/-np 后缀)
    - 钙钛矿组分元素匹配 (对 absorber_composition)
    """
    field_name = "material"
    
    gt_str = str(gt_value) if pd.notna(gt_value) else None
    if gt_str is None or gt_str.strip() == "" or gt_str.lower() == "nan":
        return MatchResult(
            field_name=field_name,
            pred_value=pred_value,
            gt_value=None,
            is_match=False,
            is_skipped=True,
            match_reason="GT is empty, skipped"
        )
    
    if pred_value is None or pred_value.strip() == "":
        return MatchResult(
            field_name=field_name,
            pred_value=None,
            gt_value=gt_str,
            is_match=False,
            match_reason="Prediction is empty"
        )
    
    # === 策略 1: 别名扩展 + 双向包含 ===
    pred_variants = expand_material_aliases(pred_value)
    gt_variants = expand_material_aliases(gt_str)
    
    is_match = False
    for pv in pred_variants:
        for gv in gt_variants:
            if pv in gv or gv in pv:
                is_match = True
                break
        if is_match:
            break
    
    # === 策略 2: 材料栈核心匹配 ===
    if not is_match:
        pred_cores = _extract_core_materials(pred_value)
        gt_cores = _extract_core_materials(gt_str)
        if pred_cores and gt_cores:
            for pc in pred_cores:
                for gc in gt_cores:
                    if pc in gc or gc in pc:
                        is_match = True
                        break
                if is_match:
                    break

    # === 策略 3: 钙钛矿组分元素匹配 (仅对 absorber_composition) ===
    if not is_match and field_name_hint == "absorber_composition":
        pred_cations = _extract_cation_set(pred_value)
        gt_cations = _extract_cation_set(gt_str)
        if pred_cations and gt_cations:
            overlap = pred_cations & gt_cations
            union = pred_cations | gt_cations
            if len(overlap) >= max(1, len(union) * 0.5):
                is_match = True
    
    return MatchResult(
        field_name=field_name,
        pred_value=pred_value,
        gt_value=gt_str,
        is_match=is_match,
        match_reason=f"Material match with alias + core + cation expansion"
    )


def _extract_core_deposition(text: str) -> Optional[str]:
    """从沉积方法描述中提取核心方法类别。"""
    t = text.lower().strip()
    for canonical, synonyms in DEPOSITION_SYNONYMS.items():
        if canonical in t:
            return canonical
        for syn in synonyms:
            if syn in t:
                return canonical
    return None


def match_deposition_field(pred_value: Optional[str], gt_value: Any) -> MatchResult:
    """
    匹配沉积方法字段 — 分层匹配策略:
      Level 1: 标准化文本完全相同
      Level 2: 核心方法类别匹配 (通过 DEPOSITION_SYNONYMS)
      Level 3: 关键词交集匹配
    """
    field_name = "deposition_method"

    gt_str = str(gt_value) if pd.notna(gt_value) else None
    if gt_str is None or gt_str.strip() == "" or gt_str.lower() == "nan":
        return MatchResult(
            field_name=field_name, pred_value=pred_value, gt_value=None,
            is_match=False, is_skipped=True, match_reason="GT is empty, skipped"
        )

    if pred_value is None or pred_value.strip() == "":
        return MatchResult(
            field_name=field_name, pred_value=None, gt_value=gt_str,
            is_match=False, match_reason="Prediction is empty"
        )

    pred_norm = normalize_text(pred_value)
    gt_norm = normalize_text(gt_str)

    # Level 1: 标准化后包含匹配
    if pred_norm in gt_norm or gt_norm in pred_norm:
        return MatchResult(
            field_name=field_name, pred_value=pred_value, gt_value=gt_str,
            is_match=True, match_reason=f"L1 contains: '{pred_norm}' vs '{gt_norm}'"
        )

    # Level 2: 核心方法类别匹配
    pred_core = _extract_core_deposition(pred_value)
    # GT 中可能包含 ">>" 分隔的多步工艺 (如 "Spin-coating >> Evaporation")
    gt_parts = re.split(r"\s*>>\s*", gt_str)
    gt_cores = [_extract_core_deposition(p) for p in gt_parts]
    gt_cores = [c for c in gt_cores if c is not None]

    if pred_core and gt_cores:
        if pred_core in gt_cores:
            return MatchResult(
                field_name=field_name, pred_value=pred_value, gt_value=gt_str,
                is_match=True,
                match_reason=f"L2 core method: pred='{pred_core}' in gt={gt_cores}"
            )

    # Level 3: 关键词交集
    pred_words = set(pred_norm.split())
    gt_words = set(gt_norm.split())
    # 去除过短的词 (a, of, the, ...)
    pred_words = {w for w in pred_words if len(w) > 2}
    gt_words = {w for w in gt_words if len(w) > 2}
    common = pred_words & gt_words
    if common and len(common) >= max(1, min(len(pred_words), len(gt_words)) * 0.4):
        return MatchResult(
            field_name=field_name, pred_value=pred_value, gt_value=gt_str,
            is_match=True,
            match_reason=f"L3 keyword overlap: {common}"
        )

    return MatchResult(
        field_name=field_name, pred_value=pred_value, gt_value=gt_str,
        is_match=False,
        match_reason=f"No match: pred='{pred_norm}', gt='{gt_norm}'"
    )


def _normalize_architecture(value: str) -> str:
    """将各种架构名称标准化为 nip / pin / other。"""
    if not value:
        return ""
    v = value.lower().strip()
    v = re.sub(r"[\s\-_]+", "", v)  # "n-i-p" → "nip"
    for canonical, aliases in ARCHITECTURE_ALIASES.items():
        if v == canonical:
            return canonical
        for alias in aliases:
            if re.sub(r"[\s\-_]+", "", alias.lower()) == v:
                return canonical
    # 部分匹配: 检查关键词
    if "nip" in v or "normal" in v or "regular" in v:
        return "nip"
    if "pin" in v or "invert" in v:
        return "pin"
    return v


def match_architecture_field(pred_value: Optional[str], gt_value: Any) -> MatchResult:
    """匹配器件架构字段 (n-i-p ↔ nip 等)。"""
    field_name = "architecture"
    gt_str = str(gt_value) if pd.notna(gt_value) else None
    if gt_str is None or gt_str.strip() == "" or gt_str.lower() == "nan":
        return MatchResult(field_name=field_name, pred_value=pred_value, gt_value=None,
                           is_match=False, is_skipped=True, match_reason="GT is empty, skipped")
    if pred_value is None or pred_value.strip() == "":
        return MatchResult(field_name=field_name, pred_value=None, gt_value=gt_str,
                           is_match=False, match_reason="Prediction is empty")
    pred_norm = _normalize_architecture(pred_value)
    gt_norm = _normalize_architecture(gt_str)
    is_match = pred_norm == gt_norm
    return MatchResult(field_name=field_name, pred_value=pred_value, gt_value=gt_str,
                       is_match=is_match,
                       match_reason=f"arch: pred='{pred_norm}', gt='{gt_norm}'")


def match_single_field(
    json_path: str,
    pred_value: Optional[str],
    gt_value: Any
) -> MatchResult:
    """根据字段类型选择匹配方法。"""
    field_name = json_path.split(".")[-1]
    
    if field_name in NUMERIC_FIELDS:
        result = match_numeric_field(pred_value, gt_value, field_name_hint=field_name)
    elif field_name == "architecture":
        result = match_architecture_field(pred_value, gt_value)
    elif field_name in MATERIAL_FIELDS:
        result = match_material_field(pred_value, gt_value, field_name_hint=field_name)
    elif field_name == "deposition_method":
        result = match_deposition_field(pred_value, gt_value)
    elif field_name in TEXT_FIELDS:
        result = match_text_field(pred_value, gt_value)
    else:
        result = match_text_field(pred_value, gt_value)
    
    result.field_name = field_name
    return result


def calculate_row_score(pred_json: Dict, gt_row: pd.Series) -> RowMatchResult:
    """
    计算预测 JSON 与单行 GT 数据的匹配分数
    """
    result = RowMatchResult(row_index=gt_row.name if hasattr(gt_row, "name") else -1)
    
    matched = 0
    evaluated = 0
    
    for json_path, csv_col in FIELD_MAPPING.items():
        # 提取预测值
        pred_value = get_nested_value(pred_json, json_path)
        
        # 提取 GT 值
        gt_value = gt_row.get(csv_col, None) if csv_col in gt_row.index else None
        
        # 匹配
        match_result = match_single_field(json_path, pred_value, gt_value)
        field_name = json_path.split(".")[-1]
        result.field_results[field_name] = match_result
        
        if not match_result.is_skipped:
            evaluated += 1
            if match_result.is_match:
                matched += 1
    
    result.matched_count = matched
    result.total_evaluated = evaluated
    result.score = matched / evaluated if evaluated > 0 else 0.0
    
    return result


def calculate_best_match(pred_json: Dict, gt_df_rows: pd.DataFrame) -> Optional[RowMatchResult]:
    """
    遍历该 DOI 下的所有 GT 行，找到得分最高的匹配
    """
    if gt_df_rows.empty:
        return None
    
    best_result: Optional[RowMatchResult] = None
    best_score = -1.0
    
    for idx, row in gt_df_rows.iterrows():
        row_result = calculate_row_score(pred_json, row)
        row_result.row_index = idx
        
        if row_result.score > best_score:
            best_score = row_result.score
            best_result = row_result
    
    return best_result


# ============================================================================
# 主评估流程
# ============================================================================

def normalize_source_name(source: str) -> str:
    """
    标准化 source 名称用于匹配
    - 递归移除扩展名 (.md, .pdf, .json 等)
    - 转小写
    - 标准化空格和 Unicode 连字符
    """
    if not source:
        return ""
    name = source
    while True:
        stem = Path(name).stem
        if stem == name:
            break
        name = stem
    name = name.lower().strip()
    # 统一 Unicode 连字符 (‐‑–—) → ASCII 连字符
    name = re.sub(r"[\u2010\u2011\u2012\u2013\u2014]", "-", name)
    name = re.sub(r"\s+", " ", name)
    return name


def load_doi_mapping(doi_csv_path: str) -> Dict[str, str]:
    """
    从 DOI 映射 CSV 加载 {normalized_source_name: doi} 映射
    CSV 格式: PDF Name, Title, DOI
    """
    doi_csv_path = Path(doi_csv_path)
    if not doi_csv_path.exists():
        logger.warning(f"DOI mapping CSV not found: {doi_csv_path}")
        return {}
    
    df = pd.read_csv(doi_csv_path)
    mapping = {}
    
    for _, row in df.iterrows():
        pdf_name = row.get("PDF Name", "")
        doi = row.get("DOI", "")
        
        if pd.notna(pdf_name) and pd.notna(doi) and doi != "Not found":
            # 标准化 PDF 名称
            normalized_name = normalize_source_name(str(pdf_name))
            if normalized_name and doi:
                mapping[normalized_name] = str(doi).strip()
    
    logger.info(f"Loaded {len(mapping)} DOI mappings from {doi_csv_path}")
    return mapping


def load_jsonl_file(jsonl_path: str, doi_mapping: Dict[str, str]) -> Dict[str, Tuple[str, Dict]]:
    """
    从 JSONL 文件加载提取结果 (适配 pipeline.py 输出的 all_papers.jsonl 格式)
    使用 DOI 映射来获取每条记录的 DOI
    返回: {normalized_doi: (original_doi, json_data)}
    """
    jsonl_path = Path(jsonl_path)
    if not jsonl_path.exists():
        raise FileNotFoundError(f"JSONL file not found: {jsonl_path}")
    
    results = {}
    total_records = 0
    matched_records = 0
    
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                record = json.loads(line)
                total_records += 1
                
                # pipeline.py 输出使用 "source_file" 字段
                source = record.get("source_file", "") or record.get("source", "")
                if not source:
                    logger.debug(f"Line {line_num}: No source_file field")
                    continue
                
                normalized_source = normalize_source_name(source)
                
                # 查找 DOI
                doi = None
                
                if normalized_source in doi_mapping:
                    doi = doi_mapping[normalized_source]
                else:
                    for mapped_source, mapped_doi in doi_mapping.items():
                        if normalized_source in mapped_source or mapped_source in normalized_source:
                            doi = mapped_doi
                            break
                        source_words = set(normalized_source.split())
                        mapped_words = set(mapped_source.split())
                        common_words = source_words & mapped_words
                        if len(common_words) >= 3:
                            doi = mapped_doi
                            break
                
                if not doi:
                    logger.debug(f"Line {line_num}: No DOI found for source: {source[:50]}...")
                    continue
                
                matched_records += 1
                doi_normalized = normalize_doi(doi)
                
                # pipeline.py 输出: merged_result 包含合并后的提取数据
                structured_data = record.get("merged_result", {})
                if not structured_data:
                    # 兼容旧格式
                    data = record.get("data", {})
                    structured_data = data.get("STRUCTURED_JSON_TEMPLATE", data)
                
                if doi_normalized not in results:
                    results[doi_normalized] = (doi, structured_data)
                    logger.debug(f"Loaded: {source[:50]}... -> DOI: {doi}")
                
            except json.JSONDecodeError as e:
                logger.warning(f"Line {line_num}: JSON decode error: {e}")
            except Exception as e:
                logger.warning(f"Line {line_num}: Error: {e}")
    
    logger.info(f"Loaded {matched_records}/{total_records} records with DOI from {jsonl_path}")
    return results


def load_json_files(json_folder: str, doi_mapping: Dict[str, str] = None) -> Dict[str, Tuple[str, Dict]]:
    """
    加载所有 JSON 文件（兼容旧的文件夹模式）
    返回: {normalized_doi: (original_doi, json_data)}
    """
    json_folder = Path(json_folder)
    
    # 检查是否是 JSONL 文件
    if json_folder.is_file() and json_folder.suffix.lower() in [".jsonl", ".json"]:
        if doi_mapping:
            return load_jsonl_file(str(json_folder), doi_mapping)
        else:
            logger.warning("JSONL file provided but no DOI mapping, trying to extract DOI from content")
            return load_jsonl_file_without_mapping(str(json_folder))
    
    # 文件夹模式
    if not json_folder.exists():
        raise FileNotFoundError(f"JSON folder not found: {json_folder}")
    
    results = {}
    for json_file in json_folder.glob("*.json"):
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            # 尝试从内容中获取 DOI，否则从文件名提取
            doi = data.get("DOI") or data.get("doi") or extract_doi_from_filename(json_file.name)
            
            # 如果有 DOI 映射，也尝试从文件名匹配
            if doi_mapping and not doi:
                normalized_name = normalize_source_name(json_file.name)
                doi = doi_mapping.get(normalized_name, None)
            
            if not doi:
                logger.debug(f"No DOI for: {json_file.name}")
                continue
                
            doi_normalized = normalize_doi(doi)
            
            results[doi_normalized] = (doi, data)
            logger.debug(f"Loaded: {json_file.name} -> DOI: {doi}")
        except Exception as e:
            logger.warning(f"Failed to load {json_file}: {e}")
    
    logger.info(f"Loaded {len(results)} JSON files from {json_folder}")
    return results


def load_jsonl_file_without_mapping(jsonl_path: str) -> Dict[str, Tuple[str, Dict]]:
    """
    从 JSONL 文件加载数据，尝试从内容中提取 DOI (无外部 DOI 映射的降级方案)
    """
    jsonl_path = Path(jsonl_path)
    results = {}
    
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                record = json.loads(line)
                structured_data = record.get("merged_result", {})
                if not structured_data:
                    data = record.get("data", {})
                    structured_data = data.get("STRUCTURED_JSON_TEMPLATE", data)
                
                doi = record.get("DOI") or record.get("doi")
                if not doi:
                    source = record.get("source_file", "") or record.get("source", "")
                    doi_match = re.search(r"10\.\d{4,}/[^\s]+", source)
                    if doi_match:
                        doi = doi_match.group()
                
                if doi:
                    doi_normalized = normalize_doi(doi)
                    if doi_normalized not in results:
                        results[doi_normalized] = (doi, structured_data)
                        
            except Exception as e:
                logger.warning(f"Line {line_num}: Error: {e}")
    
    logger.info(f"Loaded {len(results)} records from {jsonl_path}")
    return results


def load_csv_database(csv_path: str) -> pd.DataFrame:
    """
    加载 CSV 数据库并按 DOI 建立索引
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    
    df = pd.read_csv(csv_path, low_memory=False)
    logger.info(f"Loaded CSV with {len(df)} rows and {len(df.columns)} columns")
    
    # 标准化 DOI 列
    if "Ref_DOI_number" in df.columns:
        df["_doi_normalized"] = df["Ref_DOI_number"].apply(
            lambda x: normalize_doi(str(x)) if pd.notna(x) else ""
        )
    else:
        logger.warning("Column 'Ref_DOI_number' not found in CSV")
        df["_doi_normalized"] = ""
    
    return df


def analyze_doi_overlap(
    doi_mapping_csv: str,
    gt_csv_path: str,
    output_dir: Path
) -> Tuple[Dict[str, str], Set[str], Dict]:
    """
    分析 DOI 映射 CSV 和 GT 数据库 CSV 之间的 DOI 交集
    
    Returns:
        - filtered_doi_mapping: 只包含交集 DOI 的映射 {normalized_source: doi}
        - common_dois: 交集 DOI 集合（已标准化）
        - stats: 统计信息
    """
    # 加载 DOI 映射 CSV
    doi_mapping_df = pd.read_csv(doi_mapping_csv)
    logger.info(f"DOI 映射 CSV: {len(doi_mapping_df)} 条记录")
    
    # 提取有效的 DOI（排除 "Not found"）
    doi_mapping_df = doi_mapping_df[
        (doi_mapping_df['DOI'].notna()) & 
        (doi_mapping_df['DOI'] != 'Not found') &
        (doi_mapping_df['DOI'].str.strip() != '')
    ].copy()
    doi_mapping_df['_doi_normalized'] = doi_mapping_df['DOI'].apply(
        lambda x: normalize_doi(str(x))
    )
    doi_mapping_df['_source_normalized'] = doi_mapping_df['PDF Name'].apply(
        lambda x: normalize_source_name(str(x))
    )
    
    mapping_dois = set(doi_mapping_df['_doi_normalized'].dropna().unique())
    logger.info(f"DOI 映射中有效 DOI 数量: {len(mapping_dois)}")
    
    # 加载 GT 数据库 CSV
    gt_df = pd.read_csv(gt_csv_path, low_memory=False)
    logger.info(f"GT 数据库: {len(gt_df)} 条记录")
    
    if 'Ref_DOI_number' in gt_df.columns:
        gt_df['_doi_normalized'] = gt_df['Ref_DOI_number'].apply(
            lambda x: normalize_doi(str(x)) if pd.notna(x) else ""
        )
    else:
        logger.warning("GT CSV 中未找到 'Ref_DOI_number' 列")
        gt_df['_doi_normalized'] = ""
    
    gt_dois = set(gt_df['_doi_normalized'].dropna().unique())
    gt_dois.discard("")  # 移除空字符串
    logger.info(f"GT 数据库中唯一 DOI 数量: {len(gt_dois)}")
    
    # 计算交集
    common_dois = mapping_dois & gt_dois
    logger.info(f"共同 DOI 数量（交集）: {len(common_dois)}")
    
    # 过滤 DOI 映射，只保留交集中的 DOI
    filtered_rows = doi_mapping_df[
        doi_mapping_df['_doi_normalized'].isin(common_dois)
    ]
    
    filtered_doi_mapping = {}
    for _, row in filtered_rows.iterrows():
        source_norm = row['_source_normalized']
        doi = row['DOI']
        if source_norm and doi:
            filtered_doi_mapping[source_norm] = str(doi).strip()
    
    logger.info(f"过滤后的 DOI 映射: {len(filtered_doi_mapping)} 条")
    
    # 统计信息
    stats = {
        "total_mapping_records": len(pd.read_csv(doi_mapping_csv)),
        "valid_mapping_dois": len(mapping_dois),
        "total_gt_records": len(gt_df),
        "unique_gt_dois": len(gt_dois),
        "common_dois": len(common_dois),
        "filtered_mapping": len(filtered_doi_mapping),
        "only_in_mapping": len(mapping_dois - gt_dois),
        "only_in_gt": len(gt_dois - mapping_dois),
    }
    
    # 保存交集分析报告
    overlap_report_path = output_dir / "doi_overlap_analysis.txt"
    with open(overlap_report_path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("DOI 交集分析报告 / DOI Overlap Analysis\n")
        f.write("=" * 70 + "\n\n")
        
        f.write("【数据源统计 / Data Source Statistics】\n")
        f.write("-" * 40 + "\n")
        f.write(f"DOI 映射 CSV (all_papers_doi.csv):\n")
        f.write(f"  - 总记录数: {stats['total_mapping_records']}\n")
        f.write(f"  - 有效 DOI 数: {stats['valid_mapping_dois']}\n")
        f.write("\n")
        f.write(f"GT 数据库 (Perovskite_database):\n")
        f.write(f"  - 总记录数: {stats['total_gt_records']}\n")
        f.write(f"  - 唯一 DOI 数: {stats['unique_gt_dois']}\n")
        f.write("\n")
        
        f.write("【交集分析 / Overlap Analysis】\n")
        f.write("-" * 40 + "\n")
        f.write(f"共同 DOI 数量: {stats['common_dois']}\n")
        f.write(f"仅在映射中: {stats['only_in_mapping']}\n")
        f.write(f"仅在 GT 中: {stats['only_in_gt']}\n")
        f.write(f"交集比例（相对于映射）: {stats['common_dois']/stats['valid_mapping_dois']*100:.1f}%\n")
        f.write(f"交集比例（相对于 GT）: {stats['common_dois']/stats['unique_gt_dois']*100:.1f}%\n")
        f.write("\n")
        
        f.write("【筛选结果 / Filtering Result】\n")
        f.write("-" * 40 + "\n")
        f.write(f"将用于评估的 DOI 映射数: {stats['filtered_mapping']}\n")
        f.write("\n")
        f.write("=" * 70 + "\n")
    
    logger.info(f"DOI 交集分析报告已保存: {overlap_report_path}")
    
    # 打印到控制台
    print("\n" + "=" * 70)
    print("DOI 交集分析 / DOI Overlap Analysis")
    print("=" * 70)
    print(f"DOI 映射 CSV 有效 DOI: {stats['valid_mapping_dois']}")
    print(f"GT 数据库唯一 DOI: {stats['unique_gt_dois']}")
    print(f"共同 DOI（交集）: {stats['common_dois']}")
    print(f"交集比例: {stats['common_dois']/stats['valid_mapping_dois']*100:.1f}% (相对于映射)")
    print("=" * 70 + "\n")
    
    return filtered_doi_mapping, common_dois, stats


def evaluate_all(
    json_folder: str,
    csv_path: str,
    output_dir: str = ".",
    doi_mapping_csv: str = None
) -> Tuple[List[DocumentResult], pd.DataFrame]:
    """
    执行完整评估流程
    
    Args:
        json_folder: JSON 文件夹路径或 JSONL 文件路径
        csv_path: 标准数据库 CSV 文件路径
        output_dir: 输出目录
        doi_mapping_csv: DOI 映射 CSV 文件路径（可选，用于从文件名映射到 DOI）
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 如果提供了 DOI 映射，先分析交集
    doi_mapping = {}
    common_dois = None
    overlap_stats = None
    
    if doi_mapping_csv:
        # 分析 DOI 交集，只使用共同的 DOI
        doi_mapping, common_dois, overlap_stats = analyze_doi_overlap(
            doi_mapping_csv, csv_path, output_dir
        )
        
        if not doi_mapping:
            logger.error("没有找到共同的 DOI，无法进行评估")
            print("\n✗ 错误: DOI 映射和 GT 数据库之间没有共同的 DOI")
            return [], pd.DataFrame()
    
    # 加载 JSONL 数据，只使用过滤后的 DOI 映射
    json_data = load_json_files(json_folder, doi_mapping)
    
    if not json_data:
        logger.warning("没有从 JSONL 中匹配到任何记录")
        print("\n⚠ 警告: 没有从 JSONL 中匹配到任何记录")
    
    # 加载 GT 数据库
    csv_df = load_csv_database(csv_path)
    
    # 如果有交集限制，只保留交集中的 GT 数据
    if common_dois:
        csv_df = csv_df[csv_df['_doi_normalized'].isin(common_dois)]
        logger.info(f"过滤后的 GT 记录数: {len(csv_df)}")
    
    # 按 DOI 分组 CSV 数据
    csv_by_doi = csv_df.groupby("_doi_normalized")
    
    # 统计 JSONL 中匹配到的记录
    jsonl_matched = len(json_data)
    logger.info(f"JSONL 中匹配到的记录数: {jsonl_matched}")
    
    # 评估每篇论文
    all_results: List[DocumentResult] = []
    
    for doi_norm, (original_doi, pred_json) in json_data.items():
        doc_result = DocumentResult(doi=original_doi, has_gt_data=False)
        
        # 查找对应的 GT 数据
        if doi_norm in csv_by_doi.groups:
            gt_rows = csv_by_doi.get_group(doi_norm)
            doc_result.has_gt_data = True
            
            # 计算最佳匹配
            best_match = calculate_best_match(pred_json, gt_rows)
            doc_result.best_match = best_match
        else:
            doc_result.error_message = "No matching DOI found in GT CSV"
            logger.debug(f"No GT data for DOI: {original_doi}")
        
        all_results.append(doc_result)
    
    # 生成报告
    details_df = generate_details_report(all_results, output_dir)
    generate_summary_report(all_results, output_dir, overlap_stats)
    
    return all_results, details_df


def generate_details_report(results: List[DocumentResult], output_dir: Path) -> pd.DataFrame:
    """
    生成详细报告 CSV
    """
    rows = []
    
    for doc in results:
        row = {
            "DOI": doc.doi,
            "Has_GT_Data": doc.has_gt_data,
            "Best_Match_Row_Index": None,
            "Match_Score": None,
            "Matched_Fields": None,
            "Total_Evaluated": None,
            "Error": doc.error_message,
        }
        
        if doc.best_match:
            row["Best_Match_Row_Index"] = doc.best_match.row_index
            row["Match_Score"] = doc.best_match.score
            row["Matched_Fields"] = doc.best_match.matched_count
            row["Total_Evaluated"] = doc.best_match.total_evaluated
            
            # 添加每个字段的匹配结果
            for field_name, match_result in doc.best_match.field_results.items():
                row[f"{field_name}_Match"] = match_result.is_match
                row[f"{field_name}_Skipped"] = match_result.is_skipped
                row[f"{field_name}_Pred"] = match_result.pred_value
                row[f"{field_name}_GT"] = match_result.gt_value
        
        rows.append(row)
    
    df = pd.DataFrame(rows)
    output_path = output_dir / "claude-opus-4-7-cc_results.csv" 
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info(f"Details report saved to: {output_path}")
    
    return df


def generate_summary_report(results: List[DocumentResult], output_dir: Path, overlap_stats: Dict = None):
    """
    生成汇总报告 TXT
    
    Args:
        results: 评估结果列表
        output_dir: 输出目录
        overlap_stats: DOI 交集统计信息（可选）
    """
    output_path = output_dir / "claude-opus-4-7-cc_results.txt"
    
    # 统计
    total_docs = len(results)
    docs_with_gt = sum(1 for r in results if r.has_gt_data)
    docs_with_match = sum(1 for r in results if r.best_match is not None)
    
    # 字段级统计（包含 Precision, Recall, F1）
    field_stats = {}
    for field_name in ["PCE_percent", "Voc_V", "Jsc_mA_cm2", "FF_percent",
                       "absorber_composition", "htl_material", "etl_material",
                       "electrode_material", "architecture",
                       "deposition_method"]:
        tp = 0  # True Positive: 匹配成功
        fp = 0  # False Positive: 预测有值但不匹配
        fn = 0  # False Negative: GT有值但预测为空
        skipped = 0  # GT为空，跳过
        
        for doc in results:
            if doc.best_match and field_name in doc.best_match.field_results:
                fr = doc.best_match.field_results[field_name]
                if fr.is_skipped:
                    skipped += 1
                else:
                    # GT有值的情况
                    if fr.is_match:
                        tp += 1
                    else:
                        # 预测有值但不匹配
                        if fr.pred_value is not None and fr.pred_value.strip() != "":
                            fp += 1
                        # GT有值但预测为空
                        elif fr.gt_value is not None and fr.gt_value.strip() != "":
                            fn += 1
        
        # 计算指标
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        accuracy = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
        
        field_stats[field_name] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "skipped": skipped,
            "matched": tp,  # 保持兼容性
            "evaluated": tp + fp + fn,  # 保持兼容性
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score
        }
    
    # 计算总体得分
    scores = [r.best_match.score for r in results if r.best_match]
    avg_score = sum(scores) / len(scores) if scores else 0.0
    
    # 计算总体 Precision, Recall, F1 (微平均 - Micro-average)
    total_tp = sum(stats['tp'] for stats in field_stats.values())
    total_fp = sum(stats['fp'] for stats in field_stats.values())
    total_fn = sum(stats['fn'] for stats in field_stats.values())
    
    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = 2 * (micro_precision * micro_recall) / (micro_precision + micro_recall) if (micro_precision + micro_recall) > 0 else 0.0
    
    # 计算宏平均 (Macro-average)
    macro_precision = sum(stats['precision'] for stats in field_stats.values()) / len(field_stats) if field_stats else 0.0
    macro_recall = sum(stats['recall'] for stats in field_stats.values()) / len(field_stats) if field_stats else 0.0
    macro_f1 = sum(stats['f1_score'] for stats in field_stats.values()) / len(field_stats) if field_stats else 0.0
    
    # 写入报告
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("钙钛矿太阳能电池信息提取准确性评估报告\n")
        f.write("Perovskite Solar Cell Information Extraction Evaluation Report\n")
        f.write("=" * 70 + "\n\n")
        
        f.write("【概览 / Overview】\n")
        f.write("-" * 40 + "\n")
        f.write(f"处理论文总数 (Total Documents):     {total_docs}\n")
        f.write(f"有对应GT数据 (With GT Data):        {docs_with_gt}\n")
        f.write(f"成功匹配数量 (Successfully Matched): {docs_with_match}\n")
        f.write(f"平均匹配得分 (Average Match Score):  {avg_score:.2%}\n")
        f.write("\n")
        
        # 如果有交集统计信息，添加到报告
        if overlap_stats:
            f.write("【数据源交集 / Data Source Overlap】\n")
            f.write("-" * 40 + "\n")
            f.write(f"DOI 映射 CSV 有效 DOI:           {overlap_stats['valid_mapping_dois']}\n")
            f.write(f"GT 数据库唯一 DOI:                {overlap_stats['unique_gt_dois']}\n")
            f.write(f"共同 DOI (用于评估):             {overlap_stats['common_dois']}\n")
            f.write(f"JSONL 中匹配到的记录:            {total_docs}\n")
            f.write(f"覆盖率 (JSONL/共同DOI):          {total_docs/overlap_stats['common_dois']*100:.1f}%\n" if overlap_stats['common_dois'] > 0 else "")
            f.write("\n")
        
        f.write("【总体指标 / Overall Metrics】\n")
        f.write("-" * 40 + "\n")
        f.write(f"微平均 (Micro-average):\n")
        f.write(f"  Precision: {micro_precision:.2%}\n")
        f.write(f"  Recall:    {micro_recall:.2%}\n")
        f.write(f"  F1 Score:  {micro_f1:.2%}\n")
        f.write(f"\n")
        f.write(f"宏平均 (Macro-average):\n")
        f.write(f"  Precision: {macro_precision:.2%}\n")
        f.write(f"  Recall:    {macro_recall:.2%}\n")
        f.write(f"  F1 Score:  {macro_f1:.2%}\n")
        f.write("\n")
        
        f.write("【字段级准确率 / Field-Level Accuracy】\n")
        f.write("-" * 40 + "\n")
        f.write(f"{'Field Name':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'TP':>6} {'FP':>6} {'FN':>6} {'Skipped':>8}\n")
        f.write("-" * 95 + "\n")
        
        for field_name, stats in field_stats.items():
            f.write(
                f"{field_name:<25} "
                f"{stats['accuracy']:>10.1%} "
                f"{stats['precision']:>10.1%} "
                f"{stats['recall']:>10.1%} "
                f"{stats['f1_score']:>10.1%} "
                f"{stats['tp']:>6} "
                f"{stats['fp']:>6} "
                f"{stats['fn']:>6} "
                f"{stats['skipped']:>8}\n"
            )
        
        f.write("\n")
        f.write("【字段说明 / Field Descriptions】\n")
        f.write("-" * 40 + "\n")
        f.write("- PCE_percent: 光电转换效率 (Power Conversion Efficiency)\n")
        f.write("- Voc_V: 开路电压 (Open-circuit Voltage)\n")
        f.write("- Jsc_mA_cm2: 短路电流密度 (Short-circuit Current Density)\n")
        f.write("- FF_percent: 填充因子 (Fill Factor)\n")
        f.write("- absorber_composition: 钙钛矿吸光层组分\n")
        f.write("- htl_material: 空穴传输层材料\n")
        f.write("- etl_material: 电子传输层材料\n")
        f.write("- electrode_material: 背电极材料\n")
        f.write("- architecture: 器件结构 (n-i-p / p-i-n)\n")
        f.write("- deposition_method: 沉积工艺方法\n")
        f.write("\n")
        
        f.write("【匹配规则说明 / Matching Rules】\n")
        f.write("-" * 40 + "\n")
        f.write(f"- 数值字段: 允许 ±{NUMERIC_TOLERANCE:.0%} 相对误差，自动量级修正\n")
        f.write("- 材料字段: 别名替换 + 双向包含匹配\n")
        f.write("- 文本字段: 标准化后包含匹配\n")
        f.write("- 如果 GT 值为空，该字段跳过评估（不计入错误）\n")
        f.write("\n")
        
        f.write("【指标说明 / Metrics Explanation】\n")
        f.write("-" * 40 + "\n")
        f.write("- TP (True Positive): 预测有值且匹配成功\n")
        f.write("- FP (False Positive): 预测有值但不匹配\n")
        f.write("- FN (False Negative): GT有值但预测为空\n")
        f.write("- Precision = TP / (TP + FP): 预测为正例中真正为正例的比例\n")
        f.write("- Recall = TP / (TP + FN): 真正为正例中被正确预测的比例\n")
        f.write("- F1 Score = 2 * (Precision * Recall) / (Precision + Recall)\n")
        f.write("- 微平均 (Micro): 将所有字段的 TP/FP/FN 汇总后计算\n")
        f.write("- 宏平均 (Macro): 先计算每个字段的指标，再取平均\n")
        f.write("\n")
        
        f.write("=" * 70 + "\n")
        f.write("报告生成完毕 / Report Generated\n")
    
    logger.info(f"Summary report saved to: {output_path}")
    
    # 同时打印到控制台
    print("\n" + "=" * 70)
    print("评估结果摘要 / Evaluation Summary")
    print("=" * 70)
    print(f"处理论文总数: {total_docs}")
    print(f"有对应GT数据: {docs_with_gt}")
    print(f"平均匹配得分: {avg_score:.2%}")
    print("-" * 40)
    print("总体指标 (Overall Metrics):")
    print(f"  微平均 - Precision: {micro_precision:.2%}, Recall: {micro_recall:.2%}, F1: {micro_f1:.2%}")
    print(f"  宏平均 - Precision: {macro_precision:.2%}, Recall: {macro_recall:.2%}, F1: {macro_f1:.2%}")
    print("-" * 40)
    print("字段级指标 (Field-Level Metrics):")
    print(f"{'Field':<25} {'Acc':>8} {'Prec':>8} {'Rec':>8} {'F1':>8} {'TP':>5} {'FP':>5} {'FN':>5}")
    print("-" * 70)
    for field_name, stats in field_stats.items():
        print(
            f"{field_name:<25} "
            f"{stats['accuracy']:>7.1%} "
            f"{stats['precision']:>7.1%} "
            f"{stats['recall']:>7.1%} "
            f"{stats['f1_score']:>7.1%} "
            f"{stats['tp']:>5} "
            f"{stats['fp']:>5} "
            f"{stats['fn']:>5}"
        )
    print("=" * 70)


# ============================================================================
# 命令行入口
# ============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="评估钙钛矿太阳能电池信息提取准确性",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 使用 JSONL 文件 + DOI 映射 CSV
  python -m pvks.extraction.evaluate -j ./results.jsonl -c ./database.csv -d ./doi_mapping.csv
  
  # 使用 JSON 文件夹（文件名包含 DOI）
  python -m pvks.extraction.evaluate -j ./extracted_jsons -c ./database.csv
  
  # 完整示例
  python -m pvks.extraction.evaluate \\
      -j results/extracted.jsonl \\
      -c data/Perovskite_database_content_all_data.csv \\
      -d data/evaluation_papers_100_doi.csv \\
      -o data/evaluation_results
        """
    )
    
    parser.add_argument(
        "-j", "--json-folder",
        type=str,
        default="results/extracted.jsonl",
        help="提取结果文件路径（JSONL 文件或 JSON 文件夹）"
    )
    
    parser.add_argument(
        "-c", "--csv-path",
        type=str,
        default="data/Perovskite_database_content_all_data.csv",
        help="标准数据库 CSV 文件路径"
    )
    
    parser.add_argument(
        "-d", "--doi-mapping",
        type=str,
        default="data/evaluation_papers_100_doi.csv",
        help="DOI 映射 CSV 文件路径（包含 PDF Name, Title, DOI 列）"
    )
    
    parser.add_argument(
        "-o", "--output-dir",
        type=str,
        default="data/evaluation_results",
        help="输出报告的目录"
    )
    
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="显示详细日志"
    )
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        evaluate_all(
            json_folder=args.json_folder,
            csv_path=args.csv_path,
            output_dir=args.output_dir,
            doi_mapping_csv=args.doi_mapping
        )
        print("\n✓ 评估完成！请查看 evaluation_summary.txt 和 evaluation_details.csv")
    except FileNotFoundError as e:
        logger.error(str(e))
        print(f"\n✗ 错误: {e}")
        return 1
    except Exception as e:
        logger.exception("Evaluation failed")
        print(f"\n✗ 评估失败: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
