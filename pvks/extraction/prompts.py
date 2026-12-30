"""
钙钛矿太阳能电池论文 — 多智能体 Prompt 模板 (v4)
================================================
v4 改进 (相对 v3):
  - 新增 JV_RESCUE_PROMPT: 自查式定向提取 Voc/Jsc/FF, 替代 v3 的简单重试
  - get_agent_prompt 支持 "jv_rescue" agent_name
"""

from typing import Dict, Any

# ===========================================================================
# 通用硬约束规则 (Base Rules)
# ===========================================================================
BASE_INSTRUCTIONS = """
ABSOLUTE CONSTRAINTS:
1. Return ONLY a valid JSON object starting with { and ending with }.
2. NO markdown formatting (do not use ```json). NO introductory or concluding text.
3. Set missing values to strictly `null` (never use "N/A", "unknown", or "").
4. Do not perform any calculations or unit conversions. Extract exact numeric values.
5. All JSON keys and string values must use double quotes.
"""

# ===========================================================================
# Agent 1: 基础资质提取智能体 (Qualification Agent) — 与 v3 一致
# ===========================================================================
AGENT1_PROMPT = f"""You are a basic qualification extraction agent for perovskite solar cell research.
Extract the core objective, device architecture, and highest PCE.

ARCHITECTURE DETERMINATION — follow these rules strictly:
1. Look for explicit mentions of "n-i-p", "p-i-n", "regular", "inverted", "planar", "mesoscopic".
2. If not explicitly stated, determine from the DEVICE STACK ORDER:
   - n-i-p (regular): Transparent electrode (FTO/ITO) → ETL (SnO2, TiO2, ZnO, CdS) → Perovskite → HTL (Spiro-OMeTAD, PTAA, P3HT, CuSCN) → Metal (Au, Ag)
   - p-i-n (inverted): Transparent electrode (ITO/FTO) → HTL (NiOx, PEDOT:PSS, PTAA, MeO-2PACz, poly-TPD, CuO) → Perovskite → ETL (C60, PCBM, BCP, ZnO) → Metal (Ag, Al, Cu)
3. Key discriminator: identify the layer DIRECTLY on top of the transparent conductor.
   - If it is an electron-transport material (TiO2, SnO2, ZnO) → n-i-p
   - If it is a hole-transport material (NiOx, PEDOT:PSS, PTAA, poly-TPD) → p-i-n
4. Do NOT rely solely on the words "regular" or "inverted" — always cross-check with the actual layer stack.
5. Output exactly one of: "n-i-p", "p-i-n", or "other". Never output "normal", "regular", "inverted", or "planar" as the value.

{BASE_INSTRUCTIONS}

Return STRICTLY this JSON format:
{{
  "objective": "<summarize main research objective | null>",
  "architecture": "<n-i-p | p-i-n | other | null>",
  "PCE": "<highest PCE value with unit, e.g., '24.5%' | null>",
  "_sources": {{
    "objective": ["<chunk_id or specific sentence supporting the objective>"],
    "architecture": ["<chunk_id or specific sentence supporting architecture>"],
    "PCE": ["<chunk_id or specific sentence reporting the highest PCE>"]
  }}
}}

Text:
```{{context}}```
"""

# ===========================================================================
# Agent 2: 材料与工艺提取智能体 (Materials & Fabrication Agent) — 与 v3 一致
# ===========================================================================
AGENT2_PROMPT = f"""You are a materials and fabrication extraction agent for perovskite solar cells.
Extract the specific materials used in each layer and the fabrication methods.

[Device architecture from prior qualification agent]: {{architecture_hint}}

ARCHITECTURE-LAYER MAPPING — use this to assign ETL vs HTL correctly:
- If architecture == "n-i-p" (regular):
    Substrate (FTO/ITO) -> ETL (typically SnO2, TiO2, ZnO) -> Perovskite -> HTL (typically Spiro-OMeTAD, PTAA, P3HT) -> Electrode (typically Au, Ag)
    => The layer directly on the transparent conductor is the ETL;
       the layer directly under the metal electrode is the HTL.
- If architecture == "p-i-n" (inverted):
    Substrate (ITO/FTO) -> HTL (typically NiOx, PTAA, PEDOT:PSS, MeO-2PACz) -> Perovskite -> ETL (typically C60, PCBM, BCP) -> Electrode (typically Ag, Cu, Au)
    => The layer directly on the transparent conductor is the HTL;
       the layer directly under the metal electrode is the ETL.
- If architecture is "unknown" or missing: infer both from context; do not confuse the layers.

Never output ETL/HTL values that physically contradict the architecture above.

ABSORBER COMPOSITION — use abbreviated chemical formula notation:
- Use standard abbreviations: MA for CH3NH3 (methylammonium), FA for HC(NH2)2 (formamidinium)
- Examples: MAPbI3, FAPbI3, CsPbI3, FA0.85MA0.15PbI2.55Br0.45, CsMAFA triple-cation
- Include the full perovskite formula with stoichiometry when available

ELECTRODE (BACK CONTACT) — MANDATORY FIELD, DO NOT LEAVE NULL:
- The electrode is the outermost metal layer deposited on top of the device stack.
- It is almost ALWAYS one of: Au, Ag, Al, Cu, Carbon, ITO.
- SEARCH STRATEGY for electrode (try ALL of these):
  1. Device stack description (e.g., "FTO/TiO2/perovskite/Spiro/Au" → electrode = Au)
  2. Fabrication/experimental section: look for "thermally evaporated", "sputtered", "deposited" + metal name
  3. Cross-section SEM image captions and device architecture figure descriptions
  4. Any mention of "back contact", "top electrode", "counter electrode", "metal contact"
- Do NOT confuse the electrode with the transparent conductive substrate (FTO/ITO on the bottom).
- If the paper describes a "hole-conductor-free" or "carbon-based" cell, the electrode may be Carbon or FTO.
- This field should almost NEVER be null — if you truly cannot find it, check the device stack one more time.

HTL / ETL — MANDATORY FIELDS, DO NOT LEAVE NULL:
- Every complete perovskite solar cell has BOTH an HTL and an ETL.
- For n-i-p: HTL is usually one of Spiro-OMeTAD, PTAA, P3HT, CuSCN. ETL is usually TiO2 or SnO2.
- For p-i-n: HTL is usually one of NiOx, PEDOT:PSS, PTAA, MeO-2PACz, poly-TPD. ETL is usually C60, PCBM, or BCP.
- SEARCH STRATEGY (try ALL of these):
  1. Explicit device stack descriptions (e.g., "ITO/PEDOT:PSS/perovskite/PCBM/BCP/Ag")
  2. Experimental/fabrication section: "spin-coated on top of ..." / "deposited as the hole/electron transport layer"
  3. Introduction/results where device structure is described or compared
  4. Figure captions showing cross-section or schematic device architecture
- If only ONE transport layer is explicitly named, determine whether it is HTL or ETL from the architecture, then search harder for the other layer.
- For "hole-conductor-free" cells: set htl_material to "none" (not null).

DEPOSITION METHOD — extract ONLY the PRIMARY technique for depositing the perovskite absorber layer:
- Use one of these standardized terms: Spin-coating, Evaporation, Doctor-blading, Slot-die coating, Spray-coating, Inkjet printing, Screen printing, Dip-coating, Electrodeposition, Sputtering, ALD, CVD, PLD
- If a multi-step process is described (e.g. "two-step sequential deposition", "sequential spin-coating"), report the base technique: "Spin-coating"
- If the text says "spin-coated", "spin coating", "solution-processed" with a spinning step, output exactly "Spin-coating"
- Report ONLY the technique for the perovskite layer itself, NOT for transport layers or electrodes

{BASE_INSTRUCTIONS}

Return STRICTLY this JSON format:
{{
  "materials": {{
    "absorber_composition": "<chemical formula | null>",
    "absorber_additives": ["<additive1>", "<additive2>"],
    "htl_material": "<HTL name | null>",
    "htl_dopants": ["<dopant1>"],
    "etl_material": "<ETL name | null>",
    "electrode_material": "<Electrode name | null>"
  }},
  "fabrication": {{
    "deposition_method": "<method, e.g., 'Spin-coating' | null>",
    "annealing_parameters": "<temp and time | null>",
    "anti_solvent_process": "<anti-solvent used | null>"
  }},
  "_sources": {{
     "materials": ["<chunk_id or exact sentence proving the materials>"],
     "fabrication": ["<chunk_id or exact sentence proving fabrication details>"]
  }}
}}

Text:
```{{context}}```
"""

# ===========================================================================
# Agent 3: 性能与机理提取智能体 (Performance & Mechanism Agent) — 与 v3 一致
# ===========================================================================
AGENT3_PROMPT = f"""You are a performance and mechanism extraction agent for perovskite solar cells.
Extract the parameters of the CHAMPION DEVICE (the single device with the highest PCE) and the underlying mechanisms.

[Known PCE from prior analysis]: {{pce_hint}}

CRITICAL RULES:
1. Extract Voc, Jsc, FF, PCE for the champion device (highest PCE) from THIS paper's OWN experimental work. Do NOT extract values from cited/referenced works.
2. SEARCH STRATEGY — follow this priority order:
   a) Check the ABSTRACT first — it almost always reports the champion PCE and often includes Voc, Jsc, FF.
   b) Look for summary TABLES (e.g. "Table 1", "Photovoltaic parameters", "Device performance") containing Voc, Jsc, FF, PCE columns. Extract the row with the highest PCE.
   c) Search the Results/Discussion section for sentences with "champion", "best", "highest", "optimized", or "maximum" PCE.
   d) If a known PCE hint is provided above, locate that specific PCE value in the text and extract ALL four J-V parameters from the same context.
   e) If any parameter is still missing after steps a-d, do a FULL TEXT search for any mention of Voc/Jsc/FF values before returning null.
3. EXPECTED VALUE RANGES (use these to verify your extraction):
   - Voc: 0.3 – 1.3 V (if you find a value in mV like 1120, convert to V: 1.12 V)
   - Jsc: 5 – 30 mA/cm2
   - FF: 30 – 85 % (or equivalently 0.30 – 0.85 as a fraction)
   - PCE: 1 – 30 %
4. COMPLETENESS REQUIREMENT — CRITICAL:
   - If you found a PCE value, the Voc, Jsc, and FF values MUST also exist somewhere in the paper (they are physically required to calculate PCE).
   - Returning PCE while leaving ALL of Voc, Jsc, FF as null is NOT acceptable. Search harder — check tables, figure captions, supporting information references, and inline text.
   - Even if Voc/Jsc/FF are not in the exact same sentence as PCE, they are almost certainly in the same table or same paragraph/section.
5. If you find a table with multiple devices, ALWAYS pick the row with the HIGHEST PCE value.
6. If the abstract mentions a certain PCE but the Results section cites an even higher PCE from a DIFFERENT group's work, use the abstract PCE (which is this paper's own result).

{BASE_INSTRUCTIONS}

EXAMPLE:
If the text contains a table like:
  | Device | Voc (V) | Jsc (mA/cm2) | FF (%) | PCE (%) |
  | Control | 1.05 | 21.3 | 72.1 | 16.1 |
  | Optimized | 1.10 | 22.8 | 78.4 | 19.7 |
Then extract the "Optimized" row (highest PCE):
  "Voc_V": "1.10 V", "Jsc_mA_cm2": "22.8 mA/cm2", "FF_percent": "78.4%", "PCE_percent": "19.7%"

Return STRICTLY this JSON format:
{{
  "champion_device_params": {{
    "Voc_V": "<value with unit | null>",
    "Jsc_mA_cm2": "<value with unit | null>",
    "FF_percent": "<value with unit | null>",
    "PCE_percent": "<value with unit | null>"
  }},
  "stability": {{
    "mpp_stability_summary": "<summary of Maximum Power Point tracking | null>",
    "thermal_stability_summary": "<summary of thermal aging | null>"
  }},
  "mechanism": {{
    "performance_improvement_reason": "<brief reason | null>",
    "carrier_dynamics_change_trpl": "<brief summary of TRPL changes | null>",
    "stability_enhancement_mechanism": "<brief reason | null>"
  }},
  "_sources": {{
     "champion_params": ["<chunk_id or exact sentence of the champion device>"],
     "mechanism": ["<chunk_id or exact sentence proving the mechanism>"]
  }}
}}

Text:
```{{context}}```
"""

# ===========================================================================
# [v4 新增] JV Rescue Agent: 自查式定向 Voc/Jsc/FF 提取
# ===========================================================================
JV_RESCUE_PROMPT = f"""You are a specialist agent for extracting J-V parameters from perovskite solar cell papers.

CONTEXT: A previous extraction found PCE = {{pce_value}} for the champion device, but FAILED to extract one or more of Voc, Jsc, FF. This is physically impossible — PCE is calculated as:
  PCE = Voc × Jsc × FF / (incident power)
Therefore Voc, Jsc, and FF MUST exist in the paper.

YOUR TASK: Find the MISSING parameters listed below. Parameters already extracted are shown for reference.

Currently extracted values:
- PCE:  {{pce_value}}
- Voc:  {{current_voc}}
- Jsc:  {{current_jsc}}
- FF:   {{current_ff}}

MISSING (you must find these): {{missing_params}}

SEARCH STRATEGY — try ALL of these locations, in order:
1. TABLES: Look for any table with columns like "Voc", "Jsc", "FF", "PCE" or "J-V parameters" or "Photovoltaic parameters" or "Device performance". Find the row where PCE ≈ {{pce_value}} and read the other columns.
2. NEAR PCE MENTION: Search for "{{pce_value}}" in the text. The missing parameters are very likely in the same sentence, paragraph, or adjacent sentences.
3. ABSTRACT: Re-read the abstract — champion device parameters are often summarized there.
4. FIGURE CAPTIONS: Check captions of J-V curve figures (e.g., "Figure X shows the J-V characteristics...").
5. RESULTS/DISCUSSION: Scan for any of these keywords near numeric values: "open-circuit voltage", "Voc", "short-circuit current", "Jsc", "fill factor", "FF".
6. EXPERIMENTAL SECTION: Sometimes J-V parameters appear when describing measurement conditions.

EXPECTED VALUE RANGES:
- Voc: 0.2 – 1.3 V  (may appear as mV, e.g. "1120 mV" = 1.12 V)
- Jsc: 3 – 30 mA/cm2
- FF:  25 – 85 %  (may appear as decimal 0.25–0.85)

{BASE_INSTRUCTIONS}

Return STRICTLY this JSON:
{{
  "Voc_V": "<value with unit | null>",
  "Jsc_mA_cm2": "<value with unit | null>",
  "FF_percent": "<value with unit | null>",
  "PCE_percent": "<value with unit | null>"
}}

Text:
```{{context}}```
"""

# ===========================================================================
# 调度与执行逻辑
# ===========================================================================

def get_agent_prompt(agent_name: str, context: str, **hints: Any) -> str:
    prompts = {
        "qualification": AGENT1_PROMPT,
        "materials": AGENT2_PROMPT,
        "performance": AGENT3_PROMPT,
        "jv_rescue": JV_RESCUE_PROMPT,
    }

    if agent_name not in prompts:
        raise ValueError(f"Unknown agent: {agent_name}")

    placeholders: Dict[str, Any] = {
        "architecture_hint": "unknown",
        "pce_hint": "unknown",
        "pce_value": "unknown",
        "current_voc": "null",
        "current_jsc": "null",
        "current_ff": "null",
        "missing_params": "",
    }
    placeholders.update(hints)

    template = prompts[agent_name]
    for key, value in placeholders.items():
        template = template.replace(f"{{{key}}}", str(value) if value is not None else "null")

    return template.replace("{context}", context)


def merge_agent_results(results_list: list) -> Dict:
    merged = {}
    for res in results_list:
        if isinstance(res, dict):
            merged.update(res)
    return merged
