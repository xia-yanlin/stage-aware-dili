#!/usr/bin/env python3
"""Outcome-free drug/active-ingredient identity mapping for historical FAERS."""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata
from typing import Any, Iterable, Mapping

import pandas as pd


TARGET_SAFE_COLUMNS = [
    "ltkb_id",
    "compound_name",
    "registry_drug_id",
    "standardized_smiles",
    "inchikey",
    "inchikey14",
    "parent_structure_id",
]

# Identity-only normalizations.  They are fixed independent of adverse-event
# counts and intentionally conservative: a stripped form is accepted only
# when it resolves to a unique DILIrank parent.
SALT_SUFFIXES = {
    "acetate",
    "benzoate",
    "besylate",
    "bicarbonate",
    "bisulfate",
    "bitartrate",
    "bromide",
    "calcium",
    "carbonate",
    "chloride",
    "citrate",
    "dihydrochloride",
    "dipotassium",
    "disodium",
    "fumarate",
    "gluconate",
    "glucuronate",
    "hemifumarate",
    "hemisuccinate",
    "hbr",
    "hcl",
    "hydrobromide",
    "hydrchloride",
    "hydrochloride",
    "iodide",
    "lactate",
    "maleate",
    "mesilate",
    "mesylate",
    "monohydrate",
    "nitrate",
    "oxide",
    "phosphate",
    "potassium",
    "sodium",
    "succinate",
    "sulfate",
    "sulphate",
    "tartrate",
    "tosylate",
}
DOSAGE_START_RE = re.compile(
    r"\b(?:\d+(?:\.\d+)?\s*(?:mcg|mg|g|kg|ml|l|iu|unit|units|percent|%)|"
    r"tablet|tablets|capsule|capsules|injection|injectable|solution|suspension|"
    r"cream|ointment|patch|spray|powder|syrup|drops|inhalation|"
    r"extended release|delayed release|immediate release|er|xr|sr|cr|"
    r"tab|caps|inj|otc)\b.*$",
    re.I,
)


def normalize_name(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or "")).casefold()
    text = "".join(character for character in text if not unicodedata.combining(character))
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def strip_salt_suffix(value: str) -> str:
    tokens = normalize_name(value).split()
    changed = True
    while tokens and changed:
        changed = False
        if tokens[-1] in SALT_SUFFIXES:
            tokens.pop()
            changed = True
        if tokens and tokens[-1] in {"anhydrous", "hydrate", "monohydrate", "dihydrate"}:
            tokens.pop()
            changed = True
    return " ".join(tokens)


def split_active_ingredients(value: Any) -> list[str]:
    text = str(value or "").strip()
    if not text:
        return []
    # FDA Products.txt and FAERS PROD_AI use semicolons for combinations.
    # Slash is retained because it occurs inside some chemical names.
    return [part.strip() for part in re.split(r"\s*;\s*", text) if part.strip()]


def cleaned_product_name(value: Any) -> str:
    text = str(value or "")
    text = re.sub(r"\([^)]*\)", " ", text)
    text = DOSAGE_START_RE.sub(" ", text)
    return normalize_name(text)


def target_parent_id(row: Mapping[str, Any]) -> str:
    for prefix, column in (
        ("PARENT", "parent_structure_id"),
        ("IK14", "inchikey14"),
        ("REGISTRY", "registry_drug_id"),
        ("LTKB", "ltkb_id"),
    ):
        value = str(row.get(column, "") or "").strip()
        if value:
            return f"{prefix}:{value}"
    raise ValueError("DILIrank safe target row has no usable identifier")


@dataclass(frozen=True)
class IdentityMatch:
    parents: tuple[str, ...]
    method: str
    normalized_query: str
    component_count: int
    unmapped_component_count: int

    @property
    def status(self) -> str:
        if not self.parents:
            return "unmatched"
        if len(self.parents) == 1 and self.unmapped_component_count == 0:
            return "unique"
        return "multiple_or_partial"


class TargetLexicon:
    """Deterministic identity lexicon built only from safe target columns."""

    def __init__(self, frame: pd.DataFrame):
        if list(frame.columns) != TARGET_SAFE_COLUMNS:
            raise ValueError(
                f"target projection columns differ from frozen whitelist: {list(frame.columns)}"
            )
        self.frame = frame.copy()
        self.frame["target_parent_id"] = [
            target_parent_id(row) for row in self.frame.to_dict(orient="records")
        ]
        self.parent_to_ltkb: dict[str, tuple[str, ...]] = {}
        for parent, group in self.frame.groupby("target_parent_id", sort=True):
            self.parent_to_ltkb[str(parent)] = tuple(
                sorted({str(value).strip() for value in group["ltkb_id"] if str(value).strip()})
            )

        exact: dict[str, set[str]] = {}
        base: dict[str, set[str]] = {}
        for row in self.frame.itertuples(index=False):
            parent = str(row.target_parent_id)
            normalized = normalize_name(row.compound_name)
            if normalized:
                exact.setdefault(normalized, set()).add(parent)
                stripped = strip_salt_suffix(normalized)
                if stripped:
                    base.setdefault(stripped, set()).add(parent)
        self.exact = {key: tuple(sorted(value)) for key, value in exact.items()}
        self.base = {key: tuple(sorted(value)) for key, value in base.items()}
        self.product_aliases: dict[str, tuple[str, ...]] = {}

    def exact_component(self, value: Any) -> tuple[tuple[str, ...], str]:
        normalized = normalize_name(value)
        if not normalized:
            return (), "empty"
        if normalized in self.exact:
            return self.exact[normalized], "exact_target_name"
        stripped = strip_salt_suffix(normalized)
        if stripped and stripped != normalized and stripped in self.exact:
            parents = self.exact[stripped]
            if len(parents) == 1:
                return parents, "salt_to_exact_parent"
        if stripped and stripped in self.base and len(self.base[stripped]) == 1:
            return self.base[stripped], "unique_salt_base"
        return (), "unmatched"

    def install_product_aliases(self, aliases: Mapping[str, Iterable[str]]) -> None:
        installed: dict[str, tuple[str, ...]] = {}
        for alias, parents in aliases.items():
            normalized = normalize_name(alias)
            values = tuple(sorted({str(parent) for parent in parents if str(parent)}))
            if normalized and values:
                installed[normalized] = values
        self.product_aliases = installed

    def map_active_ingredient(self, value: Any) -> IdentityMatch:
        components = split_active_ingredients(value)
        parents: set[str] = set()
        methods: set[str] = set()
        unmapped = 0
        for component in components:
            matched, method = self.exact_component(component)
            if matched:
                parents.update(matched)
                methods.add(method)
            else:
                unmapped += 1
        method = "prod_ai_" + "+".join(sorted(methods)) if methods else "prod_ai_unmatched"
        return IdentityMatch(
            parents=tuple(sorted(parents)),
            method=method,
            normalized_query=";".join(
                normalize_name(component) for component in components
            ),
            component_count=len(components),
            unmapped_component_count=unmapped,
        )

    def map_drug_name(self, value: Any) -> IdentityMatch:
        normalized = normalize_name(value)
        parents, method = self.exact_component(normalized)
        if parents:
            return IdentityMatch(parents, method, normalized, 1, 0)
        if normalized in self.product_aliases:
            values = self.product_aliases[normalized]
            return IdentityMatch(values, "drugsatfda_product_alias", normalized, 1, 0)

        cleaned = cleaned_product_name(value)
        if cleaned and cleaned != normalized:
            parents, clean_method = self.exact_component(cleaned)
            if parents:
                return IdentityMatch(
                    parents,
                    "cleaned_product_" + clean_method,
                    normalized,
                    1,
                    0,
                )
            if cleaned in self.product_aliases:
                return IdentityMatch(
                    self.product_aliases[cleaned],
                    "cleaned_drugsatfda_product_alias",
                    normalized,
                    1,
                    0,
                )

        # Conservative prefix matching handles strings such as
        # "MIFEPRISTONE TABLETS 200 MG".  Every accepted prefix must be an
        # exact frozen target name and resolve to one parent.
        tokens = cleaned.split() if cleaned else normalized.split()
        candidates: set[str] = set()
        for length in range(1, min(8, len(tokens)) + 1):
            prefix = " ".join(tokens[:length])
            if prefix in self.exact and len(self.exact[prefix]) == 1:
                candidates.update(self.exact[prefix])
        if len(candidates) == 1:
            return IdentityMatch(
                tuple(candidates),
                "audit_only_exact_target_prefix",
                normalized,
                2,
                1,
            )
        if len(candidates) > 1:
            return IdentityMatch(
                tuple(sorted(candidates)),
                "audit_only_ambiguous_exact_target_prefix",
                normalized,
                2,
                1,
            )
        return IdentityMatch((), "unmatched", normalized, 1, 1)

    def map_row(self, drug_name: Any, product_active_ingredient: Any) -> IdentityMatch:
        if str(product_active_ingredient or "").strip():
            # An explicitly reported active-ingredient field is authoritative
            # for identity gating even when none of its components map. Falling
            # back to a recognizable brand/DRUGNAME would erase unmapped or
            # partial-combination evidence and could make the row falsely
            # primary-eligible.
            return self.map_active_ingredient(product_active_ingredient)
        return self.map_drug_name(drug_name)


def build_drugsatfda_aliases(
    products: pd.DataFrame, lexicon: TargetLexicon
) -> tuple[dict[str, tuple[str, ...]], dict[str, int]]:
    expected = ["DrugName", "ActiveIngredient"]
    if list(products.columns) != expected:
        raise ValueError(f"Drugs@FDA projection must be exactly {expected}")
    brand_aliases: dict[str, set[str]] = {}
    component_aliases: dict[str, set[str]] = {}
    blocked_brand_aliases: set[str] = set()
    rows_total = 0
    rows_with_target = 0
    rows_partial = 0
    brand_alias_eligible_rows = 0
    brand_alias_ineligible_rows = 0
    for row in products.itertuples(index=False):
        rows_total += 1
        matched = lexicon.map_active_ingredient(row.ActiveIngredient)
        if not matched.parents:
            continue
        rows_with_target += 1
        if matched.unmapped_component_count:
            rows_partial += 1
        # A product name is a safe single-moiety alias only when the complete
        # active-ingredient field contains exactly one fully mapped component.
        # Otherwise a partial/combination product could be collapsed to one
        # target and later appear falsely eligible for the primary identity
        # gate when PROD_AI is absent in an older FAERS row.
        alias = normalize_name(row.DrugName)
        if (
            alias
            and matched.component_count == 1
            and matched.unmapped_component_count == 0
            and len(matched.parents) == 1
        ):
            brand_aliases.setdefault(alias, set()).update(matched.parents)
            brand_alias_eligible_rows += 1
        elif alias:
            blocked_brand_aliases.add(alias)
            brand_alias_ineligible_rows += 1
        for component in split_active_ingredients(row.ActiveIngredient):
            component_alias = normalize_name(component)
            if component_alias:
                component_match, _ = lexicon.exact_component(component)
                if component_match:
                    component_aliases.setdefault(component_alias, set()).update(
                        component_match
                    )
    aliases: dict[str, set[str]] = {
        alias: set(parents)
        for alias, parents in component_aliases.items()
        if alias not in blocked_brand_aliases
    }
    for alias, parents in brand_aliases.items():
        if alias not in blocked_brand_aliases and len(parents) == 1:
            aliases.setdefault(alias, set()).update(parents)
    frozen = {key: tuple(sorted(value)) for key, value in sorted(aliases.items())}
    counts = {
        "products_rows_total": rows_total,
        "products_rows_with_any_target": rows_with_target,
        "products_rows_partial_target_mapping": rows_partial,
        "brand_alias_eligible_rows": brand_alias_eligible_rows,
        "brand_alias_ineligible_rows": brand_alias_ineligible_rows,
        "blocked_brand_alias_count": len(blocked_brand_aliases),
        "installed_alias_count": len(frozen),
        "multi_parent_alias_count": sum(len(value) > 1 for value in frozen.values()),
    }
    return frozen, counts
