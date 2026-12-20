/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Brace-delimited calls with bare keys and `<|"|>`-quoted strings.
//!
//! Syntax is parsed once into a depth-bounded tree, then resolved against the
//! tool schema in one traversal per syntax node under `MAX_VALUE_WORK`. Object
//! siblings are provisioned before their children, and branch compatibility is
//! evaluated once per object scope within `MAX_SCHEMA_WORK`, so branch checks
//! cannot re-descend or repeatedly evaluate subtrees. Exhausted schema work
//! fails open to the parsed natural value while resolved siblings stay intact.

use crate::{Result, output::tagged::Candidate};
use serde_json::{Map, Value};

const QUOTE: &str = "<|\"|>";
const MAX_SCHEMA_DEPTH: usize = 128;
const MAX_SCHEMA_WORK: usize = 32_768;
const MAX_VALUE_WORK: usize = 65_536;
const COMBINERS: [(&str, bool); 3] = [("allOf", true), ("anyOf", false), ("oneOf", false)];
const OBJ_KEYS: [&str; 4] = [
    "properties",
    "additionalProperties",
    "patternProperties",
    "required",
];
const ARR_KEYS: [&str; 3] = ["items", "prefixItems", "additionalItems"];

#[derive(Clone, Copy, PartialEq, Eq)]
struct TypeMask(u8);
impl TypeMask {
    const NULL: u8 = 1 << 0;
    const BOOL: u8 = 1 << 1;
    const INT: u8 = 1 << 2;
    const NUM: u8 = 1 << 3;
    const STR: u8 = 1 << 4;
    const ARR: u8 = 1 << 5;
    const OBJ: u8 = 1 << 6;
    const ALL: u8 = 0x7f;

    fn from_name(name: &str) -> u8 {
        match name {
            "null" => Self::NULL,
            "boolean" => Self::BOOL,
            "integer" => Self::INT,
            "number" => Self::INT | Self::NUM,
            "string" => Self::STR,
            "array" => Self::ARR,
            "object" => Self::OBJ,
            _ => 0,
        }
    }
    fn from_value(v: &Value) -> u8 {
        match v {
            Value::Null => Self::NULL,
            Value::Bool(_) => Self::BOOL,
            Value::Number(n) if is_json_integer(n) => Self::INT,
            Value::Number(_) => Self::NUM,
            Value::String(_) => Self::STR,
            Value::Array(_) => Self::ARR,
            Value::Object(_) => Self::OBJ,
        }
    }
}

/// JSON Schema 2020-12 section 6.1.1 treats finite numbers with zero fraction as integers.
fn is_json_integer(n: &serde_json::Number) -> bool {
    n.is_i64()
        || n.is_u64()
        || n.as_f64()
            .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum NumKey {
    Int(i128),
    Frac(u64),
}

fn num_key(n: &serde_json::Number) -> Option<NumKey> {
    if let Some(i) = n.as_i64() {
        return Some(NumKey::Int(i128::from(i)));
    }
    if let Some(u) = n.as_u64() {
        return Some(NumKey::Int(i128::from(u)));
    }
    let f = n.as_f64()?;
    if !f.is_finite() {
        return None;
    }
    if f.fract() == 0.0 {
        if f >= i128::MIN as f64 && f <= i128::MAX as f64 {
            return Some(NumKey::Int(f as i128));
        }
        return Some(NumKey::Frac(f.to_bits()));
    }
    let f = if f == 0.0 { 0.0 } else { f };
    Some(NumKey::Frac(f.to_bits()))
}

fn number_key(value: &Value) -> Option<NumKey> {
    match value {
        Value::Number(n) => num_key(n),
        _ => None,
    }
}

fn intersect_set<T: Clone + Eq + std::hash::Hash>(
    a: &Option<std::collections::HashSet<T>>,
    b: &Option<std::collections::HashSet<T>>,
) -> Option<std::collections::HashSet<T>> {
    match (a, b) {
        (None, other) | (other, None) => other.clone(),
        (Some(x), Some(y)) => Some(x.intersection(y).cloned().collect()),
    }
}

fn union_set<T: Clone + Eq + std::hash::Hash>(
    a: &Option<std::collections::HashSet<T>>,
    b: &Option<std::collections::HashSet<T>>,
    a_allowed: bool,
    b_allowed: bool,
) -> Option<std::collections::HashSet<T>> {
    match (a_allowed, b_allowed) {
        (false, false) => None,
        (true, false) => a.clone(),
        (false, true) => b.clone(),
        (true, true) => match (a, b) {
            (None, _) | (_, None) => None,
            (Some(x), Some(y)) => Some(x.union(y).cloned().collect()),
        },
    }
}

fn intersect_bool(a: Option<u8>, b: Option<u8>) -> Option<u8> {
    match (a, b) {
        (None, other) | (other, None) => other,
        (Some(x), Some(y)) => Some(x & y),
    }
}

fn union_bool(a: Option<u8>, b: Option<u8>, a_allowed: bool, b_allowed: bool) -> Option<u8> {
    match (a_allowed, b_allowed) {
        (false, false) => None,
        (true, false) => a,
        (false, true) => b,
        (true, true) => match (a, b) {
            (None, _) | (_, None) => None,
            (Some(x), Some(y)) => Some(x | y),
        },
    }
}

#[derive(Clone)]
struct Leaf {
    mask: u8,
    strings: Option<std::collections::HashSet<String>>,
    /// Bit 0 allows false, bit 1 allows true.
    booleans: Option<u8>,
    integers: Option<std::collections::HashSet<NumKey>>,
    fractions: Option<std::collections::HashSet<NumKey>>,
}

impl Leaf {
    fn with_mask(mask: u8) -> Self {
        Self {
            mask,
            strings: None,
            booleans: None,
            integers: None,
            fractions: None,
        }
    }
    fn literals(values: &[Value]) -> Self {
        let mut mask = 0;
        let mut strings = std::collections::HashSet::new();
        let mut booleans = 0;
        let mut integers = std::collections::HashSet::new();
        let mut fractions = std::collections::HashSet::new();
        for value in values {
            mask |= TypeMask::from_value(value);
            match value {
                Value::String(text) => {
                    strings.insert(text.clone());
                }
                Value::Bool(value) => {
                    booleans |= if *value { 2 } else { 1 };
                }
                Value::Number(number) => {
                    if let Some(key) = num_key(number) {
                        if is_json_integer(number) {
                            integers.insert(key);
                        } else {
                            fractions.insert(key);
                        }
                    }
                }
                _ => {}
            }
        }
        Self {
            mask,
            strings: Some(strings),
            booleans: Some(booleans),
            integers: Some(integers),
            fractions: Some(fractions),
        }
    }
    fn local(obj: &Map<String, Value>) -> Self {
        let mask = match obj.get("type") {
            Some(Value::String(k)) => TypeMask::from_name(k),
            Some(Value::Array(ks)) => ks
                .iter()
                .filter_map(Value::as_str)
                .fold(0, |a, k| a | TypeMask::from_name(k)),
            _ => TypeMask::ALL,
        };
        let mut constraint = Self::with_mask(mask);
        if let Some(c) = obj.get("const") {
            constraint = constraint.intersect(&Self::literals(std::slice::from_ref(c)));
        }
        if let Some(vs) = obj.get("enum").and_then(Value::as_array) {
            constraint = constraint.intersect(&Self::literals(vs));
        }
        constraint
    }
    fn with_implicit(mut self, obj: &Map<String, Value>) -> Self {
        if self.mask != TypeMask::ALL
            || obj.contains_key("type")
            || obj.contains_key("const")
            || obj.contains_key("enum")
            || COMBINERS.iter().any(|(k, _)| obj.contains_key(*k))
        {
            return self;
        }
        let mut imp = 0;
        if OBJ_KEYS.iter().any(|k| obj.contains_key(*k)) {
            imp |= TypeMask::OBJ;
        }
        if ARR_KEYS.iter().any(|k| obj.contains_key(*k)) {
            imp |= TypeMask::ARR;
        }
        if imp != 0 {
            self.mask = imp;
        }
        self
    }
    fn intersect(&self, other: &Self) -> Self {
        Self {
            mask: self.mask & other.mask,
            strings: intersect_set(&self.strings, &other.strings),
            booleans: intersect_bool(self.booleans, other.booleans),
            integers: intersect_set(&self.integers, &other.integers),
            fractions: intersect_set(&self.fractions, &other.fractions),
        }
    }
    fn union(&self, other: &Self) -> Self {
        Self {
            mask: self.mask | other.mask,
            strings: union_set(
                &self.strings,
                &other.strings,
                self.mask & TypeMask::STR != 0,
                other.mask & TypeMask::STR != 0,
            ),
            booleans: union_bool(
                self.booleans,
                other.booleans,
                self.mask & TypeMask::BOOL != 0,
                other.mask & TypeMask::BOOL != 0,
            ),
            integers: union_set(
                &self.integers,
                &other.integers,
                self.mask & TypeMask::INT != 0,
                other.mask & TypeMask::INT != 0,
            ),
            fractions: union_set(
                &self.fractions,
                &other.fractions,
                self.mask & TypeMask::NUM != 0,
                other.mask & TypeMask::NUM != 0,
            ),
        }
    }
    fn is_any(&self) -> bool {
        self.mask == TypeMask::ALL
            && self.strings.is_none()
            && self.booleans.is_none()
            && self.integers.is_none()
            && self.fractions.is_none()
    }
    fn permits(&self, value: &Value) -> bool {
        if self.mask & TypeMask::from_value(value) == 0 {
            return false;
        }
        match value {
            Value::String(s) => self
                .strings
                .as_ref()
                .map_or(true, |values| values.contains(s)),
            Value::Bool(b) => self
                .booleans
                .map_or(true, |bits| bits & if *b { 2 } else { 1 } != 0),
            Value::Number(n) if is_json_integer(n) => self.integers.as_ref().map_or(true, |values| {
                number_key(value).is_some_and(|key| values.contains(&key))
            }),
            Value::Number(_) => self.fractions.as_ref().map_or(true, |values| {
                number_key(value).is_some_and(|key| values.contains(&key))
            }),
            Value::Null => true,
            _ => true,
        }
    }
}

#[derive(Clone)]
enum Constraint {
    Any,
    Leaf(Leaf),
    All(Vec<Constraint>),
    AnyOf(Vec<Constraint>),
    OneOf(Vec<Constraint>),
    Nullable(Box<Constraint>),
}

impl Constraint {
    fn any() -> Self {
        Self::Any
    }
    fn local(obj: &Map<String, Value>) -> Self {
        Self::Leaf(Leaf::local(obj))
    }
    /// Traverse the constraint tree within the remaining schema work budget.
    /// Each traversal is bounded by `budget.remaining` without consuming the shared
    /// parse budget, because large arrays reuse one cached constraint per element.
    /// Exhaustion fails open to all types so callers keep the parsed value.
    fn mask_bounded(&self, budget: &mut SchemaBudget<'_>) -> u8 {
        let mut work = budget.remaining;
        let mut exhausted = false;
        let mask = self.mask_work(&mut work, &mut exhausted);
        if exhausted {
            budget.exhausted = true;
            TypeMask::ALL
        } else {
            mask
        }
    }
    fn mask_work(&self, work: &mut usize, exhausted: &mut bool) -> u8 {
        if *work == 0 {
            *exhausted = true;
            return TypeMask::ALL;
        }
        *work -= 1;
        match self {
            Self::Any => TypeMask::ALL,
            Self::Leaf(leaf) => leaf.mask,
            Self::All(parts) => {
                let mut mask = TypeMask::ALL;
                for part in parts {
                    mask &= part.mask_work(work, exhausted);
                    if *exhausted {
                        return TypeMask::ALL;
                    }
                }
                mask
            }
            Self::AnyOf(parts) | Self::OneOf(parts) => {
                let mut mask = 0;
                for part in parts {
                    mask |= part.mask_work(work, exhausted);
                    if *exhausted {
                        return TypeMask::ALL;
                    }
                }
                mask
            }
            Self::Nullable(inner) => inner.mask_work(work, exhausted) | TypeMask::NULL,
        }
    }
    fn is_any_bounded(&self, budget: &mut SchemaBudget<'_>) -> bool {
        let mut work = budget.remaining;
        let mut exhausted = false;
        let result = self.is_any_work(&mut work, &mut exhausted);
        if exhausted {
            budget.exhausted = true;
            true
        } else {
            result
        }
    }
    fn is_any_work(&self, work: &mut usize, exhausted: &mut bool) -> bool {
        if *work == 0 {
            *exhausted = true;
            return true;
        }
        *work -= 1;
        match self {
            Self::Any => true,
            Self::Leaf(leaf) => leaf.is_any(),
            Self::All(parts) | Self::AnyOf(parts) => {
                for part in parts {
                    if !part.is_any_work(work, exhausted) {
                        return false;
                    }
                    if *exhausted {
                        return true;
                    }
                }
                true
            }
            Self::OneOf(_) => false,
            Self::Nullable(inner) => inner.is_any_work(work, exhausted),
        }
    }
    fn with_implicit(self, obj: &Map<String, Value>) -> Self {
        match self {
            Self::Leaf(leaf) => Self::Leaf(leaf.with_implicit(obj)),
            other => other,
        }
    }
    fn with_nullable(self) -> Self {
        match self {
            Self::Any => Self::Any,
            Self::Leaf(mut leaf) => {
                leaf.mask |= TypeMask::NULL;
                Self::Leaf(leaf)
            }
            Self::Nullable(_) => self,
            other => Self::Nullable(Box::new(other)),
        }
    }
    fn intersect(self, other: Self) -> Self {
        match (self, other) {
            (Self::Any, other) | (other, Self::Any) => other,
            (Self::Leaf(a), Self::Leaf(b)) => Self::Leaf(a.intersect(&b)),
            (Self::All(mut a), Self::All(mut b)) => {
                a.append(&mut b);
                Self::All(a)
            }
            (Self::All(mut a), b) => {
                a.push(b);
                Self::All(a)
            }
            (a, Self::All(mut b)) => {
                b.insert(0, a);
                Self::All(b)
            }
            (a, b) => Self::All(vec![a, b]),
        }
    }
    fn union(self, other: Self) -> Self {
        match (self, other) {
            (Self::Any, _) | (_, Self::Any) => Self::Any,
            (Self::Leaf(a), Self::Leaf(b)) => Self::Leaf(a.union(&b)),
            (Self::AnyOf(mut a), Self::AnyOf(mut b)) => {
                a.append(&mut b);
                Self::AnyOf(a)
            }
            (Self::AnyOf(mut a), b) => {
                a.push(b);
                Self::AnyOf(a)
            }
            (a, Self::AnyOf(mut b)) => {
                b.insert(0, a);
                Self::AnyOf(b)
            }
            (a, b) => Self::AnyOf(vec![a, b]),
        }
    }
    fn one_of(mut parts: Vec<Self>) -> Self {
        if parts.len() == 1 {
            return parts.pop().expect("one branch");
        }
        Self::OneOf(parts)
    }
    fn permits_bounded(&self, value: &Value, budget: &mut SchemaBudget<'_>) -> bool {
        let mut work = budget.remaining;
        let mut exhausted = false;
        let result = self.permits_work(value, &mut work, &mut exhausted);
        if exhausted {
            budget.exhausted = true;
            true
        } else {
            result
        }
    }
    fn permits_work(&self, value: &Value, work: &mut usize, exhausted: &mut bool) -> bool {
        if *work == 0 {
            *exhausted = true;
            return true;
        }
        *work -= 1;
        match self {
            Self::Any => true,
            Self::Leaf(leaf) => leaf.permits(value),
            Self::All(parts) => {
                for part in parts {
                    if !part.permits_work(value, work, exhausted) {
                        return false;
                    }
                    if *exhausted {
                        return true;
                    }
                }
                true
            }
            Self::AnyOf(parts) => {
                for part in parts {
                    if part.permits_work(value, work, exhausted) {
                        return true;
                    }
                    if *exhausted {
                        return true;
                    }
                }
                false
            }
            Self::OneOf(parts) => {
                let mut matches = 0;
                for part in parts {
                    if part.permits_work(value, work, exhausted) {
                        matches += 1;
                        if matches > 1 {
                            return false;
                        }
                    }
                    if *exhausted {
                        return true;
                    }
                }
                matches == 1
            }
            Self::Nullable(inner) => {
                matches!(value, Value::Null)
                    || inner.permits_work(value, work, exhausted)
            }
        }
    }
}

fn constraint_has_literal(constraint: &Constraint, work: usize) -> bool {
    fn walk(constraint: &Constraint, work: &mut usize) -> bool {
        if *work == 0 {
            return false;
        }
        *work -= 1;
        match constraint {
            Constraint::Any => false,
            Constraint::Leaf(leaf) => {
                leaf.strings.is_some()
                    || leaf.booleans.is_some()
                    || leaf.integers.is_some()
                    || leaf.fractions.is_some()
            }
            Constraint::All(parts) | Constraint::AnyOf(parts) | Constraint::OneOf(parts) => {
                parts.iter().any(|part| walk(part, work))
            }
            Constraint::Nullable(inner) => walk(inner, work),
        }
    }
    let mut work = work;
    walk(constraint, &mut work)
}

#[derive(Clone)]
enum Step {
    Prop(String),
    Item(Option<usize>),
}

#[derive(Clone)]
struct ParsedSibling {
    value: Value,
    bare: Option<String>,
}

struct SiblingScope {
    level: usize,
    id: usize,
    fields: std::collections::BTreeMap<String, ParsedSibling>,
}

struct SchemaBudget<'a> {
    root: Option<&'a Value>,
    path: Vec<Step>,
    remaining: usize,
    /// Shared work budget for container traversal during schema resolution.
    value_work: usize,
    /// Provisional fields of enclosing objects, keyed by schema path depth.
    siblings: Vec<SiblingScope>,
    /// True while checking a branch against sibling values, to avoid recursing.
    matching_siblings: bool,
    /// Set when budget/depth prevents a complete evaluation; readers fail open or keep
    /// previously resolved values rather than committing a truncated constraint.
    exhausted: bool,
    next_scope_id: usize,
    /// Branch selection per (schema node, depth, sibling scope, combiner).
    branch_cache: std::collections::HashMap<(usize, usize, usize, usize), Vec<usize>>,
}
impl<'a> SchemaBudget<'a> {
    fn eval(
        &mut self,
        node: &'a Value,
        at: usize,
        is_tuple: &mut bool,
        depth: usize,
        siblings: &[SiblingScope],
    ) -> Option<Constraint> {
        if self.remaining == 0 || depth >= MAX_SCHEMA_DEPTH {
            self.exhausted = true;
            return Some(Constraint::any());
        }
        self.remaining -= 1;
        let Value::Object(obj) = node else {
            return (*node != Value::Bool(false)).then(Constraint::any);
        };
        let mut constraint = if let Some(step) = self.path.get(at).cloned() {
            let local = Constraint::local(obj).with_implicit(obj);
            let bit = match &step {
                Step::Prop(_) => TypeMask::OBJ,
                Step::Item(_) => TypeMask::ARR,
            };
            if local.mask_bounded(self) & bit == 0 {
                return None;
            }
            let child = match step {
                Step::Prop(k) => match obj.get("properties").and_then(|p| p.get(k)) {
                    Some(p) => Some(p),
                    None if obj
                        .get("patternProperties")
                        .and_then(Value::as_object)
                        .is_some_and(|p| !p.is_empty()) =>
                    {
                        None
                    }
                    None => obj.get("additionalProperties"),
                },
                Step::Item(None) => {
                    let items = obj.get("items");
                    if obj.get("prefixItems").is_some_and(Value::is_array)
                        || items.is_some_and(Value::is_array)
                    {
                        *is_tuple |= at + 1 == self.path.len();
                        None
                    } else {
                        items
                    }
                }
                Step::Item(Some(idx)) => obj
                    .get("prefixItems")
                    .and_then(Value::as_array)
                    .and_then(|p| p.get(idx))
                    .or_else(|| match obj.get("items") {
                        Some(Value::Array(t)) => t.get(idx).or_else(|| obj.get("additionalItems")),
                        items => items,
                    }),
            };
            match child {
                Some(c) => self.eval(c, at + 1, is_tuple, depth + 1, siblings)?,
                None => Constraint::any(),
            }
        } else {
            Constraint::local(obj)
        };
        for (combiner_index, (key, all)) in COMBINERS.iter().enumerate() {
            let Some(bs) = obj
                .get(*key)
                .and_then(Value::as_array)
                .filter(|b| *all || !b.is_empty())
            else {
                continue;
            };
            let selected = if *all {
                None
            } else {
                self.select_branches(node, combiner_index, bs, at, siblings, depth + 1)
            };
            let candidates: Vec<&'a Value> = match &selected {
                Some(indices) => indices.iter().map(|&index| &bs[index]).collect(),
                None => bs.iter().collect(),
            };
            if *key == "oneOf" {
                let mut branches = Vec::with_capacity(candidates.len());
                for b in candidates {
                    if self.remaining == 0 {
                        self.exhausted = true;
                        return Some(Constraint::any());
                    }
                    if let Some(branch) = self.eval(b, at, is_tuple, depth + 1, siblings) {
                        branches.push(branch);
                    }
                    if self.remaining == 0 {
                        self.exhausted = true;
                        return Some(Constraint::any());
                    }
                }
                if branches.is_empty() {
                    return None;
                }
                constraint = constraint.intersect(Constraint::one_of(branches));
                continue;
            }
            let mut sub: Option<Constraint> = all.then(Constraint::any);
            for b in candidates {
                let bm = self.eval(b, at, is_tuple, depth + 1, siblings);
                if self.remaining == 0 {
                    self.exhausted = true;
                    return Some(Constraint::any());
                }
                sub = match (*all, sub, bm) {
                    (true, Some(a), Some(b)) => Some(a.intersect(b)),
                    (true, _, _) => None,
                    (false, Some(a), Some(b)) => Some(a.union(b)),
                    (false, a, b) => a.or(b),
                };
                if (*all && sub.is_none())
                    || (!*all
                        && sub.as_ref().is_some_and(|c| c.is_any_bounded(self))
                        && (*is_tuple || !matches!(self.path.last(), Some(Step::Item(None)))))
                {
                    break;
                }
            }
            constraint = constraint.intersect(sub?);
        }
        if at == self.path.len() {
            constraint = constraint.with_implicit(obj);
            if obj.get("nullable").and_then(Value::as_bool) == Some(true) {
                constraint = constraint.with_nullable();
            }
        }
        Some(constraint)
    }
    fn select_branches(
        &mut self,
        node: &'a Value,
        combiner_index: usize,
        bs: &'a [Value],
        at: usize,
        siblings: &[SiblingScope],
        branch_depth: usize,
    ) -> Option<Vec<usize>> {
        if self.matching_siblings || bs.is_empty() {
            return None;
        }
        if self.remaining == 0 {
            self.exhausted = true;
            return None;
        }
        let scope = siblings.iter().rev().find(|scope| scope.level == at)?;
        if scope.fields.is_empty() {
            return None;
        }
        let cache_key = (node as *const Value as usize, at, scope.id, combiner_index);
        if let Some(selected) = self.branch_cache.get(&cache_key) {
            return Some(selected.clone());
        }
        let sibling_count = scope.fields.len();
        let mut scores = Vec::with_capacity(bs.len());
        for branch in bs {
            if self.remaining == 0 {
                self.exhausted = true;
                return None;
            }
            let score = self.branch_score(branch, at, siblings, branch_depth, &scope.fields);
            if self.remaining == 0 {
                self.exhausted = true;
                return None;
            }
            scores.push(score);
        }
        let compatible: Vec<(usize, (usize, usize))> = scores
            .into_iter()
            .enumerate()
            .filter_map(|(index, score)| score.map(|score| (index, score)))
            .collect();
        if compatible.is_empty() {
            return None;
        }
        let fully_direct: Vec<usize> = compatible
            .iter()
            .filter_map(|(index, (direct, _))| (*direct == sibling_count).then_some(*index))
            .collect();
        let selected = if !fully_direct.is_empty() {
            fully_direct
        } else {
            let best_weight = compatible
                .iter()
                .map(|(_, (_, weight))| *weight)
                .max()
                .expect("compatible branch");
            vec![
                compatible
                    .iter()
                    .find(|(_, (_, weight))| *weight == best_weight)
                    .map(|(index, _)| *index)
                    .expect("best branch"),
            ]
        };
        self.branch_cache.insert(cache_key, selected.clone());
        Some(selected)
    }

    fn branch_score(
        &mut self,
        branch: &'a Value,
        at: usize,
        siblings: &[SiblingScope],
        branch_depth: usize,
        fields: &std::collections::BTreeMap<String, ParsedSibling>,
    ) -> Option<(usize, usize)> {
        let old_path = std::mem::take(&mut self.path);
        let old_matching = self.matching_siblings;
        self.matching_siblings = true;
        let mut direct = 0usize;
        let mut weight = 0usize;
        let mut compatible = true;
        for (key, sibling) in fields {
            if self.remaining == 0 {
                self.exhausted = true;
                break;
            }
            let mut path = Vec::with_capacity(at + 1);
            path.extend_from_slice(&old_path[..at.min(old_path.len())]);
            path.push(Step::Prop(key.clone()));
            self.path = path;
            let mut is_tuple = false;
            match self.eval(branch, at, &mut is_tuple, branch_depth, siblings) {
                Some(constraint) => {
                    let permitted = constraint.permits_bounded(&sibling.value, self);
                    if self.exhausted {
                        break;
                    }
                    if permitted {
                        direct += 1;
                        weight += if constraint_has_literal(&constraint, self.remaining) {
                            2
                        } else {
                            1
                        };
                        continue;
                    }
                    let mut coerced = false;
                    if let Some(raw) = sibling.bare.as_deref() {
                        let mut probe = SchemaBudget {
                            root: self.root,
                            path: Vec::new(),
                            remaining: self.remaining,
                            value_work: self.value_work,
                            siblings: Vec::new(),
                            matching_siblings: true,
                            exhausted: false,
                            next_scope_id: 0,
                            branch_cache: std::collections::HashMap::new(),
                        };
                        let value = parse_bare_literal(raw, Some(&constraint), &mut probe);
                        coerced = if probe.exhausted {
                            true
                        } else {
                            constraint.permits_bounded(&value, &mut probe)
                        };
                    }
                    if !coerced {
                        compatible = false;
                        break;
                    }
                }
                None => {
                    if self.exhausted {
                        break;
                    }
                    compatible = false;
                    break;
                }
            }
        }
        self.path = old_path;
        self.matching_siblings = old_matching;
        compatible.then_some((direct, weight))
    }
    fn constraint(&mut self, is_tuple: &mut bool) -> Constraint {
        let Some(root) = self.root else {
            return Constraint::any();
        };
        let siblings = std::mem::take(&mut self.siblings);
        let constraint = self
            .eval(root, 0, is_tuple, 0, &siblings)
            .unwrap_or_else(|| Constraint::Leaf(Leaf::with_mask(0)));
        self.siblings = siblings;
        constraint
    }
}

fn parse_bare_literal(
    raw: &str,
    cached: Option<&Constraint>,
    budget: &mut SchemaBudget<'_>,
) -> Value {
    let Ok(v) = serde_json::from_str::<Value>(raw) else {
        return Value::String(raw.into());
    };
    if v.is_object() || v.is_array() {
        return Value::String(raw.into());
    }
    let computed;
    let constraint = match cached {
        Some(constraint) => constraint,
        None => {
            computed = budget.constraint(&mut false);
            &computed
        }
    };
    let m = constraint.mask_bounded(budget);
    if constraint.is_any_bounded(budget) || m & TypeMask::STR == 0 {
        return v;
    }
    let string = Value::String(raw.into());
    if !v.is_string() {
        if constraint.permits_bounded(&v, budget) {
            return v;
        }
        if constraint.permits_bounded(&string, budget) {
            return string;
        }
        if m & TypeMask::from_value(&v) != 0 {
            return v;
        }
    }
    string
}

enum ParseError {
    UnterminatedQuote,
    Other(crate::Error),
}

impl From<&str> for ParseError {
    fn from(message: &str) -> Self {
        Self::Other(message.into())
    }
}

fn quoted<'a>(text: &mut &'a str) -> Option<std::result::Result<&'a str, ParseError>> {
    let current: &'a str = text;
    let body = current.strip_prefix(QUOTE)?;
    Some(match body.split_once(QUOTE) {
        Some((value, rest)) => {
            *text = rest;
            Ok(value)
        }
        None => Err(ParseError::UnterminatedQuote),
    })
}

enum SyntaxValue {
    Quoted(String),
    Bare(String),
    Array(Vec<SyntaxValue>),
    Object(Vec<(String, SyntaxValue)>),
}

fn parse_syntax(text: &mut &str, depth: usize) -> std::result::Result<SyntaxValue, ParseError> {
    if depth > 128 {
        return Err("tool call arguments exceed the nesting bound".into());
    }
    *text = text.trim_start();
    if let Some(string) = quoted(text) {
        return Ok(SyntaxValue::Quoted(string?.into()));
    }
    let current = *text;
    let close = if let Some(rest) = current.strip_prefix('{') {
        *text = rest;
        '}'
    } else if let Some(rest) = current.strip_prefix('[') {
        *text = rest;
        ']'
    } else {
        let end = current.find([',', '}', ']']).unwrap_or(current.len());
        let raw = current[..end].trim();
        *text = &current[end..];
        if raw.is_empty() {
            return Err("tool call argument is empty".into());
        }
        return Ok(SyntaxValue::Bare(raw.to_owned()));
    };
    if close == ']' {
        let mut items = Vec::new();
        loop {
            *text = text.trim_start();
            if let Some(rest) = text.strip_prefix(']') {
                *text = rest;
                break;
            }
            if !items.is_empty() {
                *text = text
                    .strip_prefix(',')
                    .ok_or("tool call arguments require comma separators")?
                    .trim_start();
            }
            items.push(parse_syntax(text, depth + 1)?);
        }
        return Ok(SyntaxValue::Array(items));
    }
    let mut entries = Vec::new();
    loop {
        *text = text.trim_start();
        if let Some(rest) = text.strip_prefix('}') {
            *text = rest;
            break;
        }
        if !entries.is_empty() {
            *text = text
                .strip_prefix(',')
                .ok_or("tool call arguments require comma separators")?
                .trim_start();
        }
        let key = match quoted(text) {
            Some(key) => key?.to_owned(),
            None => {
                let current = *text;
                let (key, _) = current
                    .split_once(':')
                    .ok_or("tool call argument requires a key")?;
                if key.contains([',', '{', '}', '[', ']']) {
                    return Err("tool call argument requires a key".into());
                }
                *text = &current[key.len()..];
                key.trim().to_owned()
            }
        };
        *text = text
            .trim_start()
            .strip_prefix(':')
            .ok_or("tool call argument requires a key separator")?;
        if key.is_empty() {
            return Err("tool call argument key is empty".into());
        }
        let child = parse_syntax(text, depth + 1)?;
        entries.push((key, child));
    }
    Ok(SyntaxValue::Object(entries))
}

fn bare_natural(raw: &str) -> Value {
    match serde_json::from_str::<Value>(raw) {
        Ok(value) if !value.is_object() && !value.is_array() => value,
        _ => Value::String(raw.to_owned()),
    }
}

fn plain_syntax(node: &SyntaxValue) -> Value {
    match node {
        SyntaxValue::Quoted(text) => Value::String(text.clone()),
        SyntaxValue::Bare(raw) => bare_natural(raw),
        SyntaxValue::Array(items) => Value::Array(items.iter().map(plain_syntax).collect()),
        SyntaxValue::Object(entries) => Value::Object(
            entries
                .iter()
                .map(|(key, child)| (key.clone(), plain_syntax(child)))
                .collect(),
        ),
    }
}

fn resolve_syntax(
    node: &SyntaxValue,
    cached_mask: Option<&Constraint>,
    budget: &mut SchemaBudget<'_>,
) -> Value {
    if budget.value_work == 0 {
        budget.exhausted = true;
        return plain_syntax(node);
    }
    budget.value_work -= 1;
    match node {
        SyntaxValue::Quoted(text) => Value::String(text.clone()),
        SyntaxValue::Bare(raw) => parse_bare_literal(raw, cached_mask, budget),
        SyntaxValue::Array(items) => {
            let uniform_mask = if !items.is_empty() {
                budget.path.push(Step::Item(None));
                let mut is_tuple = false;
                let mask = budget.constraint(&mut is_tuple);
                if is_tuple && budget.remaining > 0 {
                    budget.path.pop();
                    None
                } else {
                    Some(mask)
                }
            } else {
                None
            };
            let mut values = Vec::with_capacity(items.len());
            for (index, item) in items.iter().enumerate() {
                let parsed = if let Some(cached) = uniform_mask.as_ref() {
                    resolve_syntax(item, Some(cached), budget)
                } else {
                    budget.path.push(Step::Item(Some(index)));
                    let parsed = resolve_syntax(item, None, budget);
                    budget.path.pop();
                    parsed
                };
                values.push(parsed);
            }
            if uniform_mask.is_some() {
                budget.path.pop();
            }
            Value::Array(values)
        }
        SyntaxValue::Object(entries) => {
            let level = budget.path.len();
            let scope_id = budget.next_scope_id;
            budget.next_scope_id += 1;
            let mut fields = std::collections::BTreeMap::new();
            for (key, child) in entries {
                let bare = match child {
                    SyntaxValue::Bare(raw) => Some(raw.clone()),
                    _ => None,
                };
                fields.insert(
                    key.clone(),
                    ParsedSibling {
                        value: plain_syntax(child),
                        bare,
                    },
                );
            }
            budget.siblings.push(SiblingScope {
                level,
                id: scope_id,
                fields,
            });
            let mut values = std::collections::BTreeMap::new();
            for (key, child) in entries {
                budget.path.push(Step::Prop(key.clone()));
                let parsed = resolve_syntax(child, None, budget);
                budget.path.pop();
                values.insert(key.clone(), parsed);
            }
            budget.siblings.pop().expect("object siblings");
            Value::Object(values.into_iter().collect())
        }
    }
}

pub struct GemmaCall;
impl GemmaCall {
    fn parse_body(body: &str, tools: &[Value], eos: bool) -> Result<Candidate> {
        let body = body.trim_start();
        let call = body
            .strip_prefix("call:")
            .or_else(|| body.strip_prefix(':'))
            .ok_or("tool call requires a call: prefix")?;
        let (name, _) = call
            .split_once('{')
            .ok_or("tool call requires brace-delimited arguments")?;
        let mut rest = &call[name.len()..];
        let name = name.trim();
        if name.is_empty() {
            return Err("tool function name is empty".into());
        }
        let function = tools
            .iter()
            .filter_map(|tool| tool.get("function"))
            .find(|function| function.get("name").and_then(Value::as_str) == Some(name));
        if eos && function.is_some_and(|f| f["strict"].as_bool() == Some(true)) {
            return Err("incomplete strict Gemma call tool call".into());
        }
        let mut budget = SchemaBudget {
            root: function.and_then(|function| function.get("parameters")),
            path: Vec::new(),
            remaining: MAX_SCHEMA_WORK,
            value_work: MAX_VALUE_WORK,
            siblings: Vec::new(),
            matching_siblings: false,
            exhausted: false,
            next_scope_id: 0,
            branch_cache: std::collections::HashMap::new(),
        };
        let syntax = match parse_syntax(&mut rest, 0) {
            Ok(syntax) => syntax,
            Err(ParseError::UnterminatedQuote) => return Ok(Candidate::IncompleteValue),
            Err(ParseError::Other(error)) => return Err(error),
        };
        if !rest.trim().is_empty() {
            return Err("unexpected content after tool call arguments".into());
        }
        let arguments = resolve_syntax(&syntax, None, &mut budget);
        Ok(Candidate::Complete(vec![(
            name.to_owned(),
            arguments.to_string(),
        )]))
    }
}
impl super::tagged::ToolDialect for GemmaCall {
    const NAME: &'static str = "Gemma call";
    const TRIM_NEWLINES: bool = false;
    const OPEN: &'static str = "<|tool_call>";
    const CLOSE: &'static str = "<tool_call|>";

    fn parse(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        match Self::parse_body(body, tools, false)? {
            Candidate::Complete(calls) => Ok(calls),
            Candidate::IncompleteValue => Err("unterminated tool call string".into()),
            Candidate::InJsonString => Err("incomplete JSON argument".into()),
        }
    }
    fn parse_candidate(body: &str, tools: &[Value]) -> Result<Candidate> {
        Self::parse_body(body, tools, false)
    }
    fn scan_value_end(tail: &str) -> std::result::Result<usize, usize> {
        match tail.find(QUOTE) {
            Some(at) => Ok(at + QUOTE.len()),
            None => Err(tail.len() - super::tagged::partial_marker(tail, &[QUOTE])),
        }
    }
    fn parse_eos(body: &str, tools: &[Value]) -> Result<Vec<(String, String)>> {
        match Self::parse_body(body, tools, true)? {
            Candidate::Complete(calls) => Ok(calls),
            Candidate::IncompleteValue => Err("unterminated tool call string".into()),
            Candidate::InJsonString => Err("incomplete JSON argument".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::tagged::ToolDialect;
    use serde_json::json;

    fn parse(body: &str, tools: &[Value]) -> Result<(String, Value)> {
        let (name, arguments) = GemmaCall::parse(body, tools)?.remove(0);
        Ok((name, serde_json::from_str(&arguments).unwrap()))
    }

    #[test]
    fn nested_values_follow_the_template_argument_syntax() {
        let body = "call:plan{a:<|\"|>x, {y}: [z]<|\"|>,b:3,c:2.50,d:true,e:null,\
                    f:[1,<|\"|>two<|\"|>,{g:[]}],h:{<|\"|>quoted key<|\"|>:-1e3},i:{}}";
        assert_eq!(
            parse(body, &[]).unwrap(),
            (
                "plan".into(),
                json!({"a":"x, {y}: [z]","b":3,"c":2.5,"d":true,"e":null,
                       "f":[1,"two",{"g":[]}],"h":{"quoted key":-1e3},"i":{}})
            )
        );
    }

    #[test]
    fn declared_string_schemas_keep_bare_literals_as_text() {
        let tools = [
            json!({"function":{"name":"lookup","parameters":{"properties":{
            "zip":{"type":"string"},"n":{"type":"integer"},
            "tags":{"type":"array","items":{"type":"string"}}}}}}),
        ];
        let body = "call:lookup{zip:02139,n:7,tags:[1,true],word:bare text}";
        assert_eq!(
            parse(body, &tools).unwrap().1,
            json!({"zip":"02139","n":7,"tags":["1","true"],"word":"bare text"})
        );
        let (name, args) = parse("call:missing{zip:02139,n:7}", &tools).unwrap();
        assert_eq!(
            (name.as_str(), args),
            ("missing", json!({"zip":"02139","n":7}))
        );
    }

    #[test]
    fn bare_openers_and_empty_arguments() {
        assert_eq!(
            parse("\n:lookup{}", &[]).unwrap(),
            ("lookup".into(), json!({}))
        );
        assert_eq!(
            parse("call:lookup{ }", &[]).unwrap(),
            ("lookup".into(), json!({}))
        );
    }

    #[test]
    fn malformed_calls_are_rejected() {
        for body in [
            "lookup{}",
            "call:{}",
            "call:lookup",
            "call:lookup{a:1",
            "call:lookup{a:<|\"|>open}",
            "call:lookup{a:<|\"|>x<|\"|> b:2}",
            "call:lookup{a:}",
            "call:lookup{:1}",
            "call:lookup{a}",
            "call:lookup{a,b:1}",
            "call:lookup{}trailing",
        ] {
            assert!(GemmaCall::parse(body, &[]).is_err(), "{body}");
        }
        let nested = format!("call:lookup{{a:{}{}}}", "[".repeat(130), "]".repeat(130));
        assert!(GemmaCall::parse(&nested, &[]).is_err());
    }

    #[test]
    fn unclosed_gemma_calls_recover_balanced_braces_at_eos_and_reject_incomplete() {
        use crate::output::{
            Input, ModelOutput, Termination,
            tagged::{OutputConfig, OutputStart, TaggedOutput},
        };
        use crate::server::output::Accumulator;

        let tools = vec![
            json!({"function":{"name":"lookup","parameters":{"properties":{
                "n":{"type":"integer"},"q":{"type":"string"}
            }}}}),
        ];
        for (text, expected_calls) in [
            (
                "<|tool_call>call:lookup{n:3,q:<|\"|>a,b<|\"|>}",
                vec![("lookup", json!({"n":3,"q":"a,b"}))],
            ),
            ("<|tool_call>call:lookup{}\n", vec![("lookup", json!({}))]),
            ("<|tool_call>:lookup{n:1}", vec![("lookup", json!({"n":1}))]),
            (
                "<|tool_call>call:lookup{n:1}<tool_call|><|tool_call>call:other{q:<|\"|>café<|\"|>}",
                vec![("lookup", json!({"n":1})), ("other", json!({"q":"café"}))],
            ),
        ] {
            for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
                let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
                    structured: false,
                    start: OutputStart::Content,
                    tools: tools.clone(),
                });
                let mut output = Accumulator::new("gemma-eos".into());
                for part in [&text[..split], &text[split..]] {
                    output
                        .apply(parser.push(Input::Text(part)).unwrap())
                        .unwrap();
                }
                output
                    .apply(parser.finish(Termination::Eos).unwrap())
                    .unwrap();
                output.finish().unwrap();
                let calls = output.message()["tool_calls"].as_array().unwrap().clone();
                assert_eq!(calls.len(), expected_calls.len(), "{text:?} split {split}");
                for ((name, expected_args), call) in expected_calls.iter().zip(calls.iter()) {
                    assert_eq!(call["function"]["name"], *name, "{text:?} split {split}");
                    let args: Value =
                        serde_json::from_str(call["function"]["arguments"].as_str().unwrap())
                            .unwrap();
                    assert_eq!(&args, expected_args, "{text:?} split {split}");
                }
            }
        }
        for invalid in [
            "<|tool_call>",
            "<|tool_call>call:lookup",
            "<|tool_call>call:lookup{n:3",
            "<|tool_call>call:lookup{q:<|\"|>open}",
            "<|tool_call>call:lookup{n:3}<tool_call",
            "<|tool_call>call:lookup{n:3}trailing",
            "<|tool_call>call:lookup{n:1}<|tool_call>call:lookup{n:2}",
        ] {
            let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            });
            parser.push(Input::Text(invalid)).unwrap();
            assert!(parser.finish(Termination::Eos).is_err(), "{invalid:?}");
        }
        // Strict tool rejects omitted `<tool_call|>` at EOS.
        let mut strict_parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: vec![
                json!({"function":{"name":"lookup","strict":true,"parameters":{
                    "type":"object","additionalProperties":false,"required":["n"],
                    "properties":{"n":{"type":"integer"}}
                }}}),
            ],
        });
        strict_parser
            .push(Input::Text("<|tool_call>call:lookup{n:3}"))
            .unwrap();
        assert!(strict_parser.finish(Termination::Eos).is_err());

        // Non-EOS termination causes always omit unclosed calls.
        for cause in [
            Termination::OutputLimit,
            Termination::UserStop,
            Termination::Cancelled,
            Termination::ExecutionError,
        ] {
            let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            });
            parser
                .push(Input::Text("<|tool_call>call:lookup{n:3}"))
                .unwrap();
            assert!(parser.finish(cause).unwrap().is_empty(), "{cause:?}");
        }
    }

    #[test]
    fn literal_closing_tool_tag_inside_quoted_string_parses_across_splits() {
        use crate::output::{
            Input, ModelOutput, Termination,
            tagged::{OutputConfig, OutputStart, TaggedOutput},
        };
        use crate::server::output::Accumulator;

        let tools = vec![
            json!({"function":{"name":"lookup","parameters":{"properties":{
                "q":{"type":"string"},"items":{"type":"array","items":{"type":"string"}}
            }}}}),
        ];
        let text = "<|tool_call>call:lookup{q:<|\"|>grep <tool_call|> pattern<|\"|>,items:[<|\"|>a<tool_call|>b<|\"|>]}<tool_call|>";
        for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
            let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
                structured: false,
                start: OutputStart::Content,
                tools: tools.clone(),
            });
            let mut output = Accumulator::new("gemma-literal-close".into());
            for part in [&text[..split], &text[split..]] {
                output
                    .apply(parser.push(Input::Text(part)).unwrap())
                    .unwrap();
            }
            output
                .apply(parser.finish(Termination::Eos).unwrap())
                .unwrap();
            output.finish().unwrap();
            let calls = output.message()["tool_calls"].as_array().unwrap().clone();
            assert_eq!(calls.len(), 1, "split {split}");
            let args: Value =
                serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(
                args,
                json!({"q": "grep <tool_call|> pattern", "items": ["a<tool_call|>b"]}),
                "split {split}"
            );
        }

        // Single-character streaming also preserves literal `<tool_call|>`.
        let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: tools.clone(),
        });
        let mut output = Accumulator::new("gemma-char-by-char".into());
        let mut char_buf = [0u8; 4];
        for ch in text.chars() {
            let s = ch.encode_utf8(&mut char_buf);
            output.apply(parser.push(Input::Text(s)).unwrap()).unwrap();
        }
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        let args: Value = serde_json::from_str(
            output.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            args,
            json!({"q": "grep <tool_call|> pattern", "items": ["a<tool_call|>b"]})
        );

        // Unterminated `<|"|>` string followed by `<tool_call|>` and EOS still fails.
        let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools: tools.clone(),
        });
        let pushed = parser.push(Input::Text(
            "<|tool_call>call:lookup{q:<|\"|>unfinished<tool_call|>",
        ));
        assert!(pushed.is_err() || parser.finish(Termination::Eos).is_err());

        // Many literal `<tool_call|>` markers inside one `<|"|>` string scan linearly.
        let repeated = "<tool_call|>".repeat(40_000);
        let large = format!("<|tool_call>call:lookup{{q:<|\"|>{repeated}<|\"|>}}<tool_call|>");
        let mut parser = TaggedOutput::<GemmaCall>::new(OutputConfig {
            structured: false,
            start: OutputStart::Content,
            tools,
        });
        let mut output = Accumulator::new("gemma-linear".into());
        for chunk in large.as_bytes().chunks(4096) {
            let s = std::str::from_utf8(chunk).unwrap();
            output.apply(parser.push(Input::Text(s)).unwrap()).unwrap();
        }
        output
            .apply(parser.finish(Termination::Eos).unwrap())
            .unwrap();
        output.finish().unwrap();
        let args: Value = serde_json::from_str(
            output.message()["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(args["q"].as_str().unwrap(), repeated);
    }

    #[test]
    fn union_and_nullable_scalars_type_bare_literals() {
        let tools = [json!({"function":{"name":"search","parameters":{
            "type":"object","properties":{
                "opt_int":{"anyOf":[{"type":"integer"},{"type":"null"}]},
                "opt_str":{"anyOf":[{"type":"string"},{"type":"null"}]},
                "str_or_int":{"anyOf":[{"type":"string"},{"type":"integer"}]},
                "one_of_str":{"oneOf":[{"type":"string"},{"type":"null"}]},
                "type_list":{"type":["string","null"]},
                "nullable_true":{"type":"string","nullable":true},
                "nullable_false":{"type":"string","nullable":false},
                "enum_str":{"enum":["true","false","123"]},
                "const_str":{"const":"123"},
                "all_of_str":{"allOf":[{"type":["string","integer"]},{"type":"string"}]},
                "all_of_nonnull":{"allOf":[{"type":["string","null"]},{"type":"string"}]},
                "all_of_int":{"allOf":[{"type":["string","number"]},{"type":["string","integer"]}]},
                "all_types_str":{"allOf":[
                    {"type":["null","boolean","number","string","array","object"],"properties":{"id":{"type":"string"}}},
                    {"type":"string"}
                ]},
                "sibling_comb_str":{"allOf":[
                    {"properties":{"id":{"type":"string"}},"anyOf":[{"type":"object"},{}]},
                    {"type":"string"}
                ]}
            }
        }}})];

        let first = "call:search{opt_int:42,opt_str:12345,str_or_int:1.5,one_of_str:0,\
                     type_list:true,nullable_true:12345,nullable_false:null,enum_str:false,\
                     const_str:123,all_of_str:42,all_of_nonnull:null,all_of_int:1.5,\
                     all_types_str:123,sibling_comb_str:456}";
        assert_eq!(
            parse(first, &tools).unwrap().1,
            json!({
                "opt_int": 42, "opt_str": "12345", "str_or_int": "1.5", "one_of_str": "0",
                "type_list": "true", "nullable_true": "12345", "nullable_false": "null",
                "enum_str": "false", "const_str": "123", "all_of_str": "42",
                "all_of_nonnull": "null", "all_of_int": "1.5",
                "all_types_str": "123", "sibling_comb_str": "456"
            })
        );

        // Null branches, integer unions, and zero-fraction floats (JSON Schema 2020-12 6.1.1).
        let second = "call:search{opt_int:null,opt_str:null,str_or_int:42,one_of_str:null,\
                      type_list:null,nullable_true:null,nullable_false:true,all_of_int:1.0}";
        assert_eq!(
            parse(second, &tools).unwrap().1,
            json!({
                "opt_int": null, "opt_str": null, "str_or_int": 42, "one_of_str": null,
                "type_list": null, "nullable_true": null, "nullable_false": "true",
                "all_of_int": 1.0
            })
        );
        assert_eq!(
            parse("call:search{str_or_int:1e2}", &tools).unwrap().1,
            json!({"str_or_int": 1e2})
        );
    }

    #[test]
    fn mixed_type_enums_and_constant_combiners_preserve_literal_constraints() {
        let tools = [json!({"function":{"name":"mixed","parameters":{
            "type":"object","properties":{
                "enum_mixed":{"enum":["123",456]},
                "enum_mixed_num":{"enum":["123",456]},
                "enum_reverse":{"enum":[456,"123"]},
                "any_const":{"anyOf":[{"const":"123"},{"const":456}]},
                "any_const_num":{"anyOf":[{"const":"123"},{"const":456}]},
                "one_const":{"oneOf":[{"const":true},{"const":"false"}]},
                "one_const_str":{"oneOf":[{"const":true},{"const":"false"}]},
                "all_const":{"allOf":[{"type":["string","integer"]},{"const":"789"}]},
                "type_enum_str":{"type":["string","integer"],"enum":["true",false]},
                "type_enum_bool":{"type":["string","integer","boolean"],"enum":["true",false]},
                "string_or_enum_num":{"anyOf":[{"type":"string"},{"enum":[456]}]},
                "string_or_enum_num_hit":{"anyOf":[{"type":"string"},{"enum":[456]}]},
                "nullable_enum":{"anyOf":[{"enum":[null,"123",456]}]},
                "nullable_enum_num":{"anyOf":[{"enum":[null,"123",456]}]},
                "mixed_list":{"type":"array","items":{"enum":["1",2]}}
            }
        }}})];

        let body = "call:mixed{enum_mixed:123,enum_mixed_num:456,enum_reverse:123,\
                     any_const:123,any_const_num:456,one_const:true,one_const_str:false,\
                     all_const:789,type_enum_str:true,type_enum_bool:false,\
                     string_or_enum_num:123,string_or_enum_num_hit:456,nullable_enum:null,\
                     nullable_enum_num:123,mixed_list:[1,2,3]}";
        assert_eq!(
            parse(body, &tools).unwrap().1,
            json!({
                "enum_mixed": "123", "enum_mixed_num": 456, "enum_reverse": "123",
                "any_const": "123", "any_const_num": 456,
                "one_const": true, "one_const_str": "false",
                "all_const": "789", "type_enum_str": "true", "type_enum_bool": false,
                "string_or_enum_num": "123", "string_or_enum_num_hit": 456,
                "nullable_enum": null, "nullable_enum_num": "123",
                "mixed_list": ["1", 2, 3]
            })
        );
    }

    #[test]
    fn mixed_combiners_preserve_integer_fractional_and_exclusive_constraints() {
        let tools = [json!({"function":{"name":"combiners","parameters":{
            "type":"object","properties":{
                "fraction_with_enum":{"anyOf":[{"type":"integer"},{"enum":["1.5",2.5]}]},
                "fraction_enum_hit":{"anyOf":[{"type":"integer"},{"enum":["1.5",2.5]}]},
                "fraction_integer_hit":{"anyOf":[{"type":"integer"},{"enum":["1.5",2.5]}]},
                "exclusive_const":{"oneOf":[{"enum":["123",123]},{"const":123}]},
                "exclusive_const_str":{"oneOf":[{"enum":["456",456]},{"const":456}]},
                "exclusive_num_hit":{"oneOf":[{"enum":["789",789]},{"const":789}]},
                "exclusive_nonoverlap":{"oneOf":[{"const":true},{"const":"false"}]},
                "all_integer_fraction":{"allOf":[{"type":"number"},{"enum":["2.5",2.5]}]},
                "nested_any_of_one_of":{"anyOf":[
                    {"oneOf":[{"enum":["123",123]},{"const":123}]},
                    {"type":"string"}
                ]},
                "nested_array":{"type":"array","items":{
                    "anyOf":[{"type":"integer"},{"enum":["1.5",2.5]}]
                }}
            }
        }}})];

        let body = "call:combiners{fraction_with_enum:1.5,fraction_enum_hit:2.5,\
                     fraction_integer_hit:3,exclusive_const:123,exclusive_const_str:456,\
                     exclusive_num_hit:789,exclusive_nonoverlap:false,\
                     all_integer_fraction:2.5,nested_any_of_one_of:123,\
                     nested_array:[1.5,2.5,3]}";
        assert_eq!(
            parse(body, &tools).unwrap().1,
            json!({
                "fraction_with_enum": "1.5",
                "fraction_enum_hit": 2.5,
                "fraction_integer_hit": 3,
                "exclusive_const": "123",
                "exclusive_const_str": "456",
                "exclusive_num_hit": "789",
                "exclusive_nonoverlap": "false",
                "all_integer_fraction": 2.5,
                "nested_any_of_one_of": "123",
                "nested_array": ["1.5", 2.5, 3]
            })
        );
    }

    #[test]
    fn exclusive_and_union_object_alternatives_preserve_sibling_branch_context() {
        let tools = [json!({"function":{"name":"choose","parameters":{
            "type":"object","properties":{
                "exclusive":{"oneOf":[
                    {"type":"object","required":["kind","v"],"properties":{
                        "kind":{"const":"a"},
                        "v":{"anyOf":[{"const":1},{"const":"1"}]}
                    }},
                    {"type":"object","required":["kind","v"],"properties":{
                        "kind":{"const":"b"},
                        "v":{"const":1}
                    }}
                ]},
                "union":{"anyOf":[
                    {"type":"object","required":["kind","v"],"properties":{
                        "kind":{"const":"a"},
                        "v":{"type":"string"}
                    }},
                    {"type":"object","required":["kind","v"],"properties":{
                        "kind":{"const":"b"},
                        "v":{"type":"integer"}
                    }}
                ]},
                "nested_exclusive":{"oneOf":[
                    {"type":"object","required":["kind","v"],"properties":{
                        "kind":{"const":"a"},
                        "v":{"oneOf":[{"enum":["1",1]},{"const":1}]}
                    }},
                    {"type":"object","required":["kind","v"],"properties":{
                        "kind":{"const":"b"},
                        "v":{"const":1}
                    }}
                ]}
            }
        }}})];

        for body in [
            "call:choose{exclusive:{kind:b,v:1},union:{kind:a,v:1},\
nested_exclusive:{kind:b,v:1}}",
            "call:choose{exclusive:{v:1,kind:b},union:{v:1,kind:a},\
nested_exclusive:{v:1,kind:b}}",
        ] {
            assert_eq!(
                parse(body, &tools).unwrap().1,
                json!({
                    "exclusive": {"kind": "b", "v": 1},
                    "union": {"kind": "a", "v": "1"},
                    "nested_exclusive": {"kind": "b", "v": 1}
                }),
                "{body}"
            );
        }
        for body in [
            "call:choose{exclusive:{kind:a,v:1},nested_exclusive:{kind:a,v:1}}",
            "call:choose{exclusive:{v:1,kind:a},nested_exclusive:{v:1,kind:a}}",
        ] {
            assert_eq!(
                parse(body, &tools).unwrap().1,
                json!({
                    "exclusive": {"kind": "a", "v": 1},
                    "nested_exclusive": {"kind": "a", "v": "1"}
                }),
                "{body}"
            );
        }
    }

    #[test]
    fn discriminated_object_nested_containers_resolve_in_either_field_order() {
        let tools = [json!({"function":{"name":"nested","parameters":{
            "type":"object","properties":{
                "array_kind":{"oneOf":[
                    {"type":"object","required":["kind","v"],"properties":{
                        "kind":{"const":"a"},
                        "v":{"type":"array","items":{"type":"string"}}
                    }},
                    {"type":"object","required":["kind","v"],"properties":{
                        "kind":{"const":"b"},
                        "v":{"type":"array","items":{"type":"integer"}}
                    }}
                ]},
                "object_kind":{"oneOf":[
                    {"type":"object","required":["kind","v"],"properties":{
                        "kind":{"const":"a"},
                        "v":{"type":"object","properties":{
                            "n":{"type":"string"},
                            "inner":{"type":"array","items":{"type":"string"}}
                        }}
                    }},
                    {"type":"object","required":["kind","v"],"properties":{
                        "kind":{"const":"b"},
                        "v":{"type":"object","properties":{
                            "n":{"type":"integer"},
                            "inner":{"type":"array","items":{"type":"integer"}}
                        }}
                    }}
                ]}
            }
        }}})];

        for body in [
            "call:nested{array_kind:{kind:a,v:[1,2]},object_kind:{kind:a,v:{n:1,inner:[2]}}}",
            "call:nested{array_kind:{v:[1,2],kind:a},object_kind:{v:{n:1,inner:[2]},kind:a}}",
        ] {
            assert_eq!(
                parse(body, &tools).unwrap().1,
                json!({
                    "array_kind": {"kind": "a", "v": ["1", "2"]},
                    "object_kind": {"kind": "a", "v": {"n": "1", "inner": ["2"]}}
                }),
                "{body}"
            );
        }
        for body in [
            "call:nested{array_kind:{kind:b,v:[1,2]},object_kind:{kind:b,v:{n:1,inner:[2]}}}",
            "call:nested{array_kind:{v:[1,2],kind:b},object_kind:{v:{n:1,inner:[2]},kind:b}}",
        ] {
            assert_eq!(
                parse(body, &tools).unwrap().1,
                json!({
                    "array_kind": {"kind": "b", "v": [1, 2]},
                    "object_kind": {"kind": "b", "v": {"n": 1, "inner": [2]}}
                }),
                "{body}"
            );
        }
    }

    #[test]
    fn wide_discriminated_object_preserves_resolved_strings_within_budget() {
        const FIELD_COUNT: usize = 128;
        let mut props_a = serde_json::Map::new();
        let mut props_b = serde_json::Map::new();
        props_a.insert("kind".into(), json!({"const":"a"}));
        props_b.insert("kind".into(), json!({"const":"b"}));
        for index in 0..FIELD_COUNT {
            props_a.insert(format!("f{index}"), json!({"type":"string"}));
            props_b.insert(format!("f{index}"), json!({"type":"integer"}));
        }
        let tools = [json!({"function":{"name":"wide_object","parameters":{
            "type":"object","properties":{
                "wide":{"oneOf":[
                    {"type":"object","required":["kind"],"properties":props_a},
                    {"type":"object","required":["kind"],"properties":props_b}
                ]}
            }
        }}})];
        let mut body = String::from("call:wide_object{wide:{kind:a");
        for index in 0..FIELD_COUNT {
            body.push_str(&format!(",f{index}:123"));
        }
        body.push_str("}}");
        let parsed = parse(&body, &tools).unwrap().1;
        let wide = parsed["wide"].as_object().unwrap();
        assert_eq!(wide["kind"], "a");
        for index in 0..FIELD_COUNT {
            assert_eq!(
                wide[&format!("f{index}")],
                json!("123"),
                "field f{index} lost its resolved string type"
            );
        }
    }

    #[test]
    fn nested_containers_propagate_schemas_through_combiners() {
        let tools = [json!({"function":{"name":"run","parameters":{
            "type":"object","properties":{
                "opt_list":{"anyOf":[
                    {"type":"array","items":{"anyOf":[{"type":"string"},{"type":"null"}]}},
                    {"type":"null"}
                ]},
                "obj_list":{"anyOf":[
                    {"type":"array","items":{"type":"object","properties":{"id":{"type":"string"}}}},
                    {"type":"null"}
                ]},
                "open_list":{"anyOf":[
                    {"type":"array","items":{"type":"string"}},
                    {"type":"array"}
                ]},
                "tuple_2020":{"oneOf":[
                    {"type":"array","prefixItems":[{"type":"string"},{"type":"integer"}],"items":{"type":"string"}},
                    {"type":"null"}
                ]},
                "tuple_07":{"anyOf":[
                    {"type":"array","items":[{"type":"string"},{"type":"integer"}],"additionalItems":{"type":"string"}},
                    {"type":"null"}
                ]},
                "tuple_forbid":{"anyOf":[
                    {"prefixItems":[{"type":"string"}],"items":false},
                    {"type":"array","items":{"type":"string"}}
                ]},
                "tuple_open_tail":{"anyOf":[
                    {"prefixItems":[{"type":"string"}]},
                    {"type":"array","items":{"type":"string"}}
                ]},
                "opt_dict":{"anyOf":[
                    {"type":"object","additionalProperties":{"anyOf":[{"type":"string"},{"type":"null"}]}},
                    {"type":"null"}
                ]},
                "all_of_obj":{"allOf":[
                    {"type":"object","properties":{"k":{"type":["string","integer"]}}},
                    {"anyOf":[
                        {"type":"object","properties":{"kind":{"const":"a"},"k":{"type":"string"}}},
                        {"type":"object","properties":{"kind":{"const":"b"},"other":{"type":"boolean"}}}
                    ]}
                ]},
                "all_of_forbid":{"allOf":[
                    {"type":"object","properties":{"k":{"type":["string","integer"]}}},
                    {"anyOf":[
                        {"type":"object","properties":{"k":{"type":"string"}},"additionalProperties":false},
                        {"type":"object","properties":{"other":{"type":"boolean"}},"additionalProperties":false}
                    ]}
                ]},
                "strict_union":{"anyOf":[
                    {"type":"object","properties":{"a_only":{"type":"string"}},"additionalProperties":false},
                    {"type":"object","properties":{"b_only":{"type":"integer"}},"additionalProperties":false}
                ]},
                "pattern_obj":{"type":"object","patternProperties":{"^x":{"type":"string"}}},
                "empty_pat":{"type":"object","patternProperties":{},"additionalProperties":{"type":"string"}},
                "null_obj":{"type":"object","nullable":true,"properties":{"id":{"type":"string"}}},
                "null_arr":{"type":"array","nullable":true,"items":{"type":"string"}},
                "union_obj":{"type":["object","null"],"properties":{"id":{"type":"string"}}},
                "arr_of_tuples":{"type":"array","items":{"type":"array","prefixItems":[{"type":"string"},{"type":"integer"}]}},
                "tuple_after_all":{"anyOf":[
                    {"type":"array","items":{"type":["null","boolean","number","string","array","object"],"properties":{"id":{"type":"string"}}}},
                    {"type":"array","prefixItems":[{"type":"object","properties":{"id":{"type":"string"}}}]}
                ]}
            }
        }}})];

        let body = "call:run{opt_list:[123,null,true],obj_list:[{id:42}],open_list:[123],\
                    tuple_2020:[true,7,123],tuple_07:[123,7,true],tuple_forbid:[1,2],\
                    tuple_open_tail:[1,2],opt_dict:{a:123,b:null},all_of_obj:{k:42,other:true},\
                    all_of_forbid:{k:42},strict_union:{a_only:12345},pattern_obj:{x1:123},\
                    empty_pat:{k:123},null_obj:{id:123},null_arr:[123,null],union_obj:{id:456},\
                    arr_of_tuples:[[1,2],[true,3]],tuple_after_all:[{id:789}]}";
        assert_eq!(
            parse(body, &tools).unwrap().1,
            json!({
                "opt_list": ["123", null, "true"], "obj_list": [{"id": "42"}], "open_list": [123],
                "tuple_2020": ["true", 7, "123"], "tuple_07": ["123", 7, "true"],
                "tuple_forbid": ["1", "2"], "tuple_open_tail": ["1", 2],
                "opt_dict": {"a": "123", "b": null}, "all_of_obj": {"k": 42, "other": true},
                "all_of_forbid": {"k": "42"}, "strict_union": {"a_only": "12345"},
                "pattern_obj": {"x1": 123}, "empty_pat": {"k": "123"},
                "null_obj": {"id": "123"}, "null_arr": ["123", "null"],
                "union_obj": {"id": "456"}, "arr_of_tuples": [["1", 2], ["true", 3]],
                "tuple_after_all": [{"id": "789"}]
            })
        );
        // Base `["string", "integer"]` in `all_of_obj` still coerces bare booleans to strings,
        // and container `nullable: true` does not leak into non-nullable child properties.
        assert_eq!(
            parse("call:run{all_of_obj:{k:true},null_obj:{id:null}}", &tools)
                .unwrap()
                .1,
            json!({"all_of_obj": {"k": "true"}, "null_obj": {"id": "null"}})
        );

        // Union[ModelA, dict/Any] keeps properties unconstrained across open branch shapes.
        for open_branch in [
            json!(true),
            json!({}),
            json!({"type": "object"}),
            json!({"description": "any value"}),
            json!({"type": "object", "additionalProperties": true}),
        ] {
            let union_any = [json!({"function":{"name":"u","parameters":{"anyOf":[
                {"type":"object","properties":{"k":{"type":"string"}}},
                open_branch
            ]}}})];
            assert_eq!(
                parse("call:u{k:12345}", &union_any).unwrap().1,
                json!({"k": 12345})
            );
        }

        // Non-tuple array item schema is hoisted once per array, keeping large arrays typed.
        let n = 20_000;
        let mut large = String::with_capacity(n * 2 + 24);
        large.push_str("call:run{opt_list:[");
        for i in 0..n {
            if i > 0 {
                large.push(',');
            }
            large.push('1');
        }
        large.push_str("]}");
        let arr = parse(&large, &tools).unwrap().1["opt_list"]
            .as_array()
            .unwrap()
            .clone();
        assert_eq!(arr.len(), n);
        assert_eq!(arr[0], json!("1"));
        assert_eq!(arr[n - 1], json!("1"));
    }

    #[test]
    fn mutually_dependent_sibling_coercion_is_order_independent() {
        let branches = json!([
            {"type": "object", "required": ["kind", "x", "y"], "properties": {
                "kind": {"const": "a"},
                "x": {"type": "string"},
                "y": {"type": "string"}
            }},
            {"type": "object", "required": ["kind", "x", "y"], "properties": {
                "kind": {"const": "b"},
                "x": {"type": "integer"},
                "y": {"type": "integer"}
            }}
        ]);
        let tools = [json!({"function": {"name": "mutual", "parameters": {
            "type": "object", "properties": {
                "one": {"oneOf": branches},
                "any": {"anyOf": branches}
            }
        }}})];
        for body in [
            "call:mutual{one:{x:1,y:2,kind:a},any:{x:1,y:2,kind:a}}",
            "call:mutual{one:{y:2,x:1,kind:a},any:{kind:a,y:2,x:1}}",
            "call:mutual{one:{kind:a,x:1,y:2},any:{kind:a,x:1,y:2}}",
        ] {
            assert_eq!(
                parse(body, &tools).unwrap().1,
                json!({
                    "one": {"kind": "a", "x": "1", "y": "2"},
                    "any": {"kind": "a", "x": "1", "y": "2"}
                }),
                "{body}"
            );
        }
        for body in [
            "call:mutual{one:{x:1,y:2,kind:b},any:{x:1,y:2,kind:b}}",
            "call:mutual{one:{kind:b,x:1,y:2},any:{kind:b,y:2,x:1}}",
        ] {
            assert_eq!(
                parse(body, &tools).unwrap().1,
                json!({
                    "one": {"kind": "b", "x": 1, "y": 2},
                    "any": {"kind": "b", "x": 1, "y": 2}
                }),
                "{body}"
            );
        }
    }

    #[test]
    fn nested_single_property_chains_keep_later_typed_siblings_resolved() {
        const CHAIN_DEPTH: usize = 18;
        let mut chain_schema = json!({"type": "string"});
        for _ in 0..CHAIN_DEPTH {
            chain_schema = json!({"type": "object", "properties": {"n": chain_schema}});
        }
        let tools = [json!({"function": {"name": "chain", "parameters": {
            "type": "object", "properties": {
                "chain": chain_schema,
                "tail": {"type": "string"}
            }
        }}})];
        let mut body = String::from("call:chain{chain:");
        for _ in 0..CHAIN_DEPTH {
            body.push_str("{n:");
        }
        body.push_str("123");
        for _ in 0..CHAIN_DEPTH {
            body.push('}');
        }
        body.push_str(",tail:456}");
        let mut expected_chain = json!("123");
        for _ in 0..CHAIN_DEPTH {
            expected_chain = json!({"n": expected_chain});
        }
        assert_eq!(
            parse(&body, &tools).unwrap().1,
            json!({"chain": expected_chain, "tail": "456"})
        );
    }

    #[test]
    fn nested_quoted_leaf_chains_without_schema_are_balanced() {
        const CHAIN_DEPTH: usize = 24;
        let mut body = String::from("call:chain{chain:");
        for _ in 0..CHAIN_DEPTH {
            body.push_str("{n:");
        }
        body.push_str("<|\"|>leaf<|\"|>");
        for _ in 0..CHAIN_DEPTH {
            body.push('}');
        }
        body.push('}');
        let mut expected_chain = json!("leaf");
        for _ in 0..CHAIN_DEPTH {
            expected_chain = json!({"n": expected_chain});
        }
        assert_eq!(
            parse(&body, &[]).unwrap().1,
            json!({"chain": expected_chain})
        );
    }

    #[test]
    fn deep_and_wide_schemas_fail_open_within_work_budget() {
        // Alternating allOf/anyOf exceeding MAX_SCHEMA_DEPTH fails open cleanly.
        let mut deep_obj = json!({"type": "object", "properties": {"id": {"type": "string"}}});
        let mut deep_leaf = json!({"type": "string"});
        for i in 0..160 {
            deep_obj = if i % 2 == 0 {
                json!({"allOf": [deep_obj]})
            } else {
                json!({"anyOf": [deep_obj, {"type": "null"}]})
            };
            deep_leaf = json!({"allOf": [deep_leaf]});
        }
        let deep_tools = [json!({"function": {"name": "deep", "parameters": deep_obj}})];
        assert_eq!(
            parse("call:deep{id:12345}", &deep_tools).unwrap().1,
            json!({"id": 12345})
        );
        let leaf_tools = [json!({"function": {"name": "leaf", "parameters": {
            "type": "object", "properties": {"id": deep_leaf}
        }}})];
        assert_eq!(
            parse("call:leaf{id:12345}", &leaf_tools).unwrap().1,
            json!({"id": 12345})
        );

        // Wide tuple union over a large array exhausts MAX_SCHEMA_WORK and fails open fast.
        let wide_branches: Vec<Value> = (0..256)
            .map(|_| json!({"type": "array", "prefixItems": [{"type": "string"}], "items": {"type": "string"}}))
            .collect();
        let wide_schema = json!({"type": "object", "properties": {"a": {"anyOf": wide_branches}}});
        let wide_tools = [json!({"function": {"name": "wide", "parameters": wide_schema}})];
        let n = 2_000;
        let mut body = String::with_capacity(n * 2 + 16);
        body.push_str("call:wide{a:[");
        for i in 0..n {
            if i > 0 {
                body.push(',');
            }
            body.push('1');
        }
        body.push_str("]}");
        let (_, args) = parse(&body, &wide_tools).unwrap();
        let arr = args["a"].as_array().unwrap();
        assert_eq!(arr.len(), n);
        assert_eq!(arr[0], json!("1"));
        assert_eq!(arr[n - 1], json!(1));
    }

    #[test]
    fn object_alternative_probing_keeps_coherent_coerced_branch() {
        let branches = json!([
            {"type": "object", "required": ["kind", "x"], "properties": {
                "kind": {"const": 1},
                "x": {"type": "string"}
            }},
            {"type": "object", "required": ["kind", "x"], "properties": {
                "kind": {"const": "1"},
                "x": {"type": "integer"}
            }}
        ]);
        let tools = [json!({"function": {"name": "discriminate", "parameters": {
            "type": "object", "properties": {
                "one": {"oneOf": branches},
                "any": {"anyOf": branches}
            }
        }}})];
        for body in [
            "call:discriminate{one:{kind:1,x:2},any:{kind:1,x:2}}",
            "call:discriminate{any:{x:2,kind:1},one:{x:2,kind:1}}",
        ] {
            assert_eq!(
                parse(body, &tools).unwrap().1,
                json!({
                    "one": {"kind": 1, "x": "2"},
                    "any": {"kind": 1, "x": "2"}
                }),
                "{body}"
            );
        }
        for body in [
            "call:discriminate{one:{kind:<|\"|>1<|\"|>,x:2},any:{kind:<|\"|>1<|\"|>,x:2}}",
            "call:discriminate{any:{x:2,kind:<|\"|>1<|\"|>},one:{x:2,kind:<|\"|>1<|\"|>}}",
        ] {
            assert_eq!(
                parse(body, &tools).unwrap().1,
                json!({
                    "one": {"kind": "1", "x": 2},
                    "any": {"kind": "1", "x": 2}
                }),
                "{body}"
            );
        }
    }

    #[test]
    fn two_property_chains_preserve_later_typed_siblings_in_either_order() {
        const DEPTH: usize = 18;
        let mut chain_schema = json!({"type": "string"});
        for _ in 0..DEPTH {
            chain_schema = json!({"type": "object", "properties": {
                "n": chain_schema,
                "s": {"type": "string"}
            }});
        }
        let tools = [json!({"function": {"name": "chain", "parameters": {
            "type": "object", "properties": {
                "chain": chain_schema,
                "tail": {"type": "string"}
            }
        }}})];
        for chain_first in [true, false] {
            for n_first in [true, false] {
                let mut chain = String::new();
                for _ in 0..DEPTH {
                    if n_first {
                        chain.push_str("{n:");
                    } else {
                        chain.push_str("{s:<|\"|>side<|\"|>,n:");
                    }
                }
                chain.push_str("<|\"|>leaf<|\"|>");
                for _ in 0..DEPTH {
                    if n_first {
                        chain.push_str(",s:<|\"|>side<|\"|>}");
                    } else {
                        chain.push('}');
                    }
                }
                let body = if chain_first {
                    format!("call:chain{{chain:{chain},tail:456}}")
                } else {
                    format!("call:chain{{tail:456,chain:{chain}}}")
                };
                let mut expected_chain = json!("leaf");
                for _ in 0..DEPTH {
                    expected_chain = json!({"n": expected_chain, "s": "side"});
                }
                assert_eq!(
                    parse(&body, &tools).unwrap().1,
                    json!({"chain": expected_chain, "tail": "456"}),
                    "chain_first={chain_first} n_first={n_first}"
                );
            }
        }

        // An undeclared (absent-schema) chain must not starve a later typed sibling.
        let tail_only_tools = [json!({"function": {"name": "chain", "parameters": {
            "type": "object", "properties": {"tail": {"type": "string"}}
        }}})];
        for tail_first in [false, true] {
            let mut chain = String::new();
            for _ in 0..DEPTH {
                chain.push_str("{n:");
            }
            chain.push_str("<|\"|>leaf<|\"|>");
            for _ in 0..DEPTH {
                chain.push_str(",s:<|\"|>side<|\"|>}");
            }
            let body = if tail_first {
                format!("call:chain{{tail:456,chain:{chain}}}")
            } else {
                format!("call:chain{{chain:{chain},tail:456}}")
            };
            let mut expected_chain = json!("leaf");
            for _ in 0..DEPTH {
                expected_chain = json!({"n": expected_chain, "s": "side"});
            }
            assert_eq!(
                parse(&body, &tail_only_tools).unwrap().1,
                json!({"chain": expected_chain, "tail": "456"}),
                "tail_first={tail_first}"
            );
        }
    }

    #[test]
    fn wide_discriminated_object_resolves_with_late_discriminator_and_typed_tail() {
        const FIELDS: usize = 128;
        let mut props_a = serde_json::Map::new();
        let mut props_b = serde_json::Map::new();
        props_a.insert("kind".into(), json!({"const": "a"}));
        props_b.insert("kind".into(), json!({"const": "b"}));
        for index in 0..FIELDS {
            props_a.insert(format!("f{index}"), json!({"type": "string"}));
            props_b.insert(format!("f{index}"), json!({"type": "integer"}));
        }
        let tools = [json!({"function": {"name": "wide_late", "parameters": {
            "type": "object", "properties": {
                "wide": {"oneOf": [
                    {"type": "object", "required": ["kind"], "properties": props_a},
                    {"type": "object", "required": ["kind"], "properties": props_b}
                ]},
                "tail": {"type": "string"}
            }
        }}})];
        for (kind, string_fields) in [("a", true), ("b", false)] {
            let mut body = String::from("call:wide_late{wide:{");
            for index in 0..FIELDS {
                body.push_str(&format!("f{index}:123,"));
            }
            body.push_str(&format!("kind:{kind}}},tail:456}}"));
            let parsed = parse(&body, &tools).unwrap().1;
            assert_eq!(parsed["tail"], "456");
            let wide = parsed["wide"].as_object().unwrap();
            assert_eq!(wide["kind"], kind);
            for index in 0..FIELDS {
                let expected = if string_fields {
                    json!("123")
                } else {
                    json!(123)
                };
                assert_eq!(
                    wide[&format!("f{index}")],
                    expected,
                    "field f{index} lost its resolved type for kind={kind}"
                );
            }
        }
    }
}
