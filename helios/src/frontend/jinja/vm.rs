/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use serde_json::{Map, Value as Json};

use super::compiler::{Binary, Instruction as I, Unary};
use super::value::{LoopValue, Notes, Value};
use super::{CompiledTemplate, Error, Mark, RenderedTemplate, Result};

struct Scope {
    undo: usize,
    id: usize,
    closures: usize,
}
struct Closure<'a> {
    definition: u32,
    scope: usize,
    captured: Option<Vec<Value<'a>>>,
}
struct Vm<'a> {
    template: &'a CompiledTemplate,
    slots: Vec<Value<'a>>,
    stamps: Vec<usize>,
    scope: usize,
    serial: usize,
    scopes: Vec<Scope>,
    closures: Vec<Closure<'a>>,
    undo: Vec<(u32, Value<'a>, usize)>,
    stack: Vec<Value<'a>>,
    loops: Vec<Rc<LoopValue<'a>>>,
    output: String,
    captures: Vec<(String, Notes)>,
    notes: Notes,
    marks: Vec<Mark>,
    depth: usize,
    hint_texts: Vec<&'a str>,
}

pub(super) fn render(
    template: &CompiledTemplate,
    context: &Map<String, Json>,
    hints: &[(usize, usize)],
    defaults: &[&str],
) -> Result<RenderedTemplate> {
    let mut hint_texts = Vec::new();
    for &(message, count) in hints {
        let Some(message) = context
            .get("messages")
            .and_then(|messages| messages.get(message))
        else {
            continue;
        };
        let Some(content) = message.get("content") else {
            continue;
        };
        let text = match content {
            Json::String(text) if count == 1 => Some(text.as_str()),
            Json::Array(parts) => count
                .checked_sub(1)
                .and_then(|index| parts.get(index))
                .and_then(|part| part.get("text"))
                .and_then(Json::as_str),
            _ => None,
        };
        if let Some(text) = text {
            hint_texts.push(text);
        }
    }
    let mut vm = Vm {
        template,
        slots: template
            .names
            .iter()
            .map(|s| match context.get(s) {
                Some(value) if defaults.contains(&s.as_str()) => Value::constant(value),
                Some(value) => Value::json(value),
                None if s == "strftime_now" => Value::Builtin,
                None => Value::Undefined,
            })
            .collect(),
        stamps: vec![0; template.names.len()],
        scope: 0,
        serial: 0,
        scopes: Vec::new(),
        closures: Vec::new(),
        undo: Vec::new(),
        stack: Vec::with_capacity(16),
        loops: Vec::new(),
        output: String::new(),
        captures: Vec::new(),
        notes: Notes::default(),
        marks: Vec::new(),
        depth: 0,
        hint_texts,
    };
    vm.run(0)?;
    vm.marks.extend(vm.notes.hints.into_iter().map(Mark::Hint));
    Ok(RenderedTemplate {
        text: vm.output,
        marks: vm.marks,
        ordinary: vm.notes.ordinary,
    })
}

impl<'a> Vm<'a> {
    fn pop(&mut self) -> Value<'a> {
        self.stack
            .pop()
            .expect("compiler balances the operand stack")
    }
    fn enter(&mut self) {
        self.scopes.push(Scope {
            undo: self.undo.len(),
            id: self.scope,
            closures: self.closures.len(),
        });
        self.serial += 1;
        self.scope = self.serial;
    }
    fn leave(&mut self) {
        for i in self.scopes.last().unwrap().closures..self.closures.len() {
            let closure = &self.closures[i];
            if closure.scope == self.scope && closure.captured.is_none() {
                let values = self.template.macros[closure.definition as usize]
                    .captures
                    .iter()
                    .map(|&s| self.slots[s as usize].clone())
                    .collect();
                self.closures[i].captured = Some(values);
            }
        }
        let scope = self.scopes.pop().unwrap();
        for (slot, value, stamp) in self.undo.drain(scope.undo..).rev() {
            self.slots[slot as usize] = value;
            self.stamps[slot as usize] = stamp;
        }
        self.scope = scope.id;
    }
    fn lexical(&self, slot: u32, scope: usize) -> Value<'a> {
        let mut value = &self.slots[slot as usize];
        let mut stamp = self.stamps[slot as usize];
        if stamp > scope {
            for (s, previous, previous_stamp) in self.undo.iter().rev() {
                if *s == slot {
                    value = previous;
                    stamp = *previous_stamp;
                    if stamp <= scope {
                        break;
                    }
                }
            }
        }
        value.clone()
    }
    fn store(&mut self, slot: u32, value: Value<'a>) {
        let value = self.hinted(value);
        let index = slot as usize;
        if self.scope != 0 && self.stamps[index] != self.scope {
            self.undo.push((
                slot,
                std::mem::take(&mut self.slots[index]),
                self.stamps[index],
            ));
            self.stamps[index] = self.scope;
        }
        self.slots[index] = value;
    }
    fn iteration(&mut self, id: u32) -> Result<()> {
        let value = self.loops.last().unwrap().clone();
        let item = value.items[value.index.get()].clone();
        self.store(self.template.loop_symbol, Value::Loop(value));
        self.loop_variables(id, item)
    }
    fn loop_variables(&mut self, id: u32, item: Value<'a>) -> Result<()> {
        let vars = &self.template.loops[id as usize].variables;
        if vars.len() == 1 {
            self.store(vars[0], item);
        } else {
            let items = item.iter()?;
            if items.len() != vars.len() {
                return Err(Error::new("cannot unpack sequence of different length"));
            }
            for (&slot, value) in vars.iter().zip(items) {
                self.store(slot, value);
            }
        }
        Ok(())
    }
    fn hinted(&self, value: Value<'a>) -> Value<'a> {
        if let Value::Str(text) | Value::Text(text) = value
            && self
                .hint_texts
                .iter()
                .any(|hint| !text.is_empty() && std::ptr::eq(*hint, text))
        {
            let notes = Notes { hints: vec![text.len()], ordinary: value.ordinary() };
            return Value::annotated(text.to_owned(), notes);
        }
        value
    }
    fn emit(&mut self, value: Value<'a>) {
        self.hinted(value).append(&mut self.output, &mut self.notes);
    }
    fn capture(&mut self) {
        self.captures.push((
            std::mem::take(&mut self.output),
            std::mem::take(&mut self.notes),
        ));
    }
    fn end_capture(&mut self) -> Value<'a> {
        let (output, notes) = self.captures.pop().unwrap();
        let text = std::mem::replace(&mut self.output, output);
        Value::annotated(text, std::mem::replace(&mut self.notes, notes))
    }
    fn run(&mut self, start: u32) -> Result<()> {
        self.depth += 1;
        if self.depth > 128 {
            return Err(Error::new("macro recursion limit exceeded"));
        }
        let mut pc = start as usize;
        let result = (|| {
            while pc < self.template.code.len() {
                let op = self.template.code[pc];
                pc += 1;
                match op {
                    I::Text(id) => self
                        .output
                        .push_str(self.template.constants[id as usize].as_str().unwrap()),
                    I::Constant(id) => self
                        .stack
                        .push(Value::constant(&self.template.constants[id as usize])),
                    I::Load(id) => self.stack.push(self.slots[id as usize].clone()),
                    I::Store(id) => {
                        let v = self.pop();
                        self.store(id, v);
                    }
                    I::StoreAttr(slot, name) | I::AppendAttr(slot, name) => {
                        let value = self.pop();
                        let Value::Namespace(ns) = &self.slots[slot as usize] else {
                            return Err(Error::new(
                                "cannot assign attribute of non-namespace object",
                            ));
                        };
                        let mut ns = ns.borrow_mut();
                        let name = &self.template.names[name as usize];
                        if let Some((_, old)) =
                            ns.iter_mut().find(|(key, _)| key.as_str() == Some(name))
                        {
                            if matches!(op, I::AppendAttr(..)) {
                                match (old, value) {
                                    (Value::List(items), value)
                                        if value.sequence() && value.as_str().is_none() =>
                                    {
                                        Rc::make_mut(items).extend(value.iter()?)
                                    }
                                    (old, value) => {
                                        *old = binary(Binary::Add, std::mem::take(old), value)?
                                    }
                                }
                            } else {
                                *old = value;
                            }
                        } else if matches!(op, I::AppendAttr(..)) {
                            return Err(Error::new("undefined namespace attribute"));
                        } else {
                            ns.push((Value::string(name.clone()), value));
                        }
                    }
                    I::Attr(name) => {
                        let v = self.pop();
                        if matches!(v, Value::Undefined) {
                            return Err(Error::new("undefined value"));
                        }
                        let value = self.hinted(v.attr(&self.template.names[name as usize]));
                        self.stack.push(value);
                    }
                    I::Index => {
                        let key = self.pop();
                        let v = self.pop();
                        if matches!(v, Value::Undefined) {
                            return Err(Error::new("undefined value"));
                        }
                        let value = self.hinted(v.index(&key));
                        self.stack.push(value);
                    }
                    I::Slice => {
                        let step = self.pop();
                        let end = self.pop();
                        let begin = self.pop();
                        let v = self.pop();
                        self.stack.push(slice(v, begin, end, step)?);
                    }
                    I::List(n) => {
                        let items = self.stack.split_off(self.stack.len() - n as usize);
                        self.stack.push(Value::list(items));
                    }
                    I::Map(n) => {
                        let values = self.stack.split_off(self.stack.len() - 2 * n as usize);
                        let mut pairs = Vec::with_capacity(n as usize);
                        let mut values = values.into_iter();
                        while let Some(key) = values.next() {
                            let key = if key.as_str().is_some() {
                                key
                            } else {
                                ordinary_result(Value::string(key.text()), || key.has_ordinary())
                            };
                            pairs.push((key, values.next().unwrap()));
                        }
                        self.stack.push(Value::Map(Rc::new(pairs)));
                    }
                    I::Unary(op) => {
                        let v = self.pop();
                        self.stack.push(match op {
                            Unary::Not => Value::Bool(!v.truthy()),
                            Unary::Pos => v,
                            Unary::Neg => match v {
                                Value::Int(v) => Value::Int(
                                    v.checked_neg()
                                        .ok_or_else(|| Error::new("integer overflow"))?,
                                ),
                                _ => Value::Float(
                                    -v.number()
                                        .ok_or_else(|| Error::new("cannot negate non-number"))?,
                                ),
                            },
                        });
                    }
                    I::Binary(op) => {
                        let b = self.pop();
                        let a = self.pop();
                        self.stack.push(binary(op, a, b)?);
                    }
                    I::Test(id) | I::Filter(id) | I::Method(id) | I::Call(id) => {
                        let call = &self.template.calls[id as usize];
                        let count = call.positional + call.keywords.len();
                        let arguments = self.stack.split_off(self.stack.len() - count);
                        let name = self.template.names[call.name as usize].as_str();
                        let (args, kw) = arguments.split_at(call.positional);
                        let kwargs: Vec<_> = call
                            .keywords
                            .iter()
                            .zip(kw)
                            .map(|(key, v)| {
                                (self.template.names[*key as usize].as_str(), v.clone())
                            })
                            .collect();
                        let result = match op {
                            I::Call(_) => {
                                if let Value::Macro(id) = self.slots[call.name as usize] {
                                    let direct =
                                        matches!(self.template.code.get(pc), Some(I::Emit));
                                    let value = self.macro_call(id, args, &kwargs, direct)?;
                                    if direct {
                                        pc += 1;
                                        continue;
                                    }
                                    value
                                } else {
                                    function(name, args, &kwargs)?
                                }
                            }
                            I::Test(_) => {
                                let v = self.pop();
                                Value::Bool(test(name, &v, args)?)
                            }
                            I::Filter(_) => {
                                let v = self.pop();
                                self.hinted(filter(
                                    name,
                                    v,
                                    args,
                                    &kwargs,
                                    !self.hint_texts.is_empty(),
                                )?)
                            }
                            _ => {
                                let v = self.pop();
                                self.hinted(method(name, v, args, &kwargs)?)
                            }
                        };
                        self.stack.push(result);
                    }
                    I::Emit => {
                        let v = self.pop();
                        self.emit(v);
                    }
                    I::Join(count, strict) | I::EmitJoined(count, strict) => {
                        let start = self.stack.len() - count as usize;
                        let values = &self.stack[start..];
                        if strict && values.iter().any(|v| v.as_str().is_none()) {
                            return Err(Error::new("string addition requires strings"));
                        }
                        let size = values.iter().map(|v| v.as_str().map_or(0, str::len)).sum();
                        if matches!(op, I::EmitJoined(..)) {
                            self.output.reserve(size);
                            for index in start..self.stack.len() {
                                self.emit(self.stack[index].clone());
                            }
                            self.stack.truncate(start);
                        } else {
                            let mut text = String::with_capacity(size);
                            let mut notes = Notes::default();
                            for v in self.stack.drain(start..) {
                                v.append(&mut text, &mut notes);
                            }
                            self.stack.push(Value::annotated(text, notes));
                        }
                    }
                    I::Drop => {
                        self.pop();
                    }
                    I::Jump(target) => pc = target as usize,
                    I::JumpFalse(target) => {
                        if !self.pop().truthy() {
                            pc = target as usize;
                        }
                    }
                    I::And(target) => {
                        if !self.stack.last().unwrap().truthy() {
                            pc = target as usize;
                        } else {
                            self.pop();
                        }
                    }
                    I::Or(target) => {
                        if self.stack.last().unwrap().truthy() {
                            pc = target as usize;
                        } else {
                            self.pop();
                        }
                    }
                    I::For(id) => {
                        let mut items = self.pop().iter()?;
                        if let Some(filter) = self.template.loops[id as usize].filter {
                            self.enter();
                            let mut selected = Vec::new();
                            for item in items {
                                self.loop_variables(id, item.clone())?;
                                self.run(filter)?;
                                if self.pop().truthy() {
                                    selected.push(item);
                                }
                            }
                            self.leave();
                            items = selected;
                        }
                        let empty = items.is_empty();
                        self.loops.push(Rc::new(LoopValue {
                            items,
                            index: Cell::new(0),
                        }));
                        self.enter();
                        if empty {
                            pc = self.template.loops[id as usize].empty as usize;
                        } else {
                            self.iteration(id)?;
                        }
                    }
                    I::Next(id) => {
                        let lp = self.loops.last().unwrap();
                        let next = lp.index.get() + 1;
                        lp.index.set(next);
                        if next < lp.items.len() {
                            self.leave();
                            self.enter();
                            self.iteration(id)?;
                            pc = self.template.loops[id as usize].body as usize;
                        } else {
                            pc = self.template.loops[id as usize].end as usize;
                        }
                    }
                    I::EndLoop => {
                        self.loops.pop();
                        self.leave();
                    }
                    I::Break(id) => pc = self.template.loops[id as usize].end as usize,
                    I::Continue(id) => pc = self.template.loops[id as usize].next as usize,
                    I::Macro(slot, id) => {
                        let closure = self.closures.len() as u32;
                        self.closures.push(Closure {
                            definition: id,
                            scope: self.scope,
                            captured: None,
                        });
                        self.store(slot, Value::Macro(closure));
                    }
                    I::Return => break,
                    I::Capture => self.capture(),
                    I::EndCapture => {
                        let value = self.end_capture();
                        self.stack.push(value);
                    }
                    I::Mark => self.marks.push(Mark::Byte(self.output.len())),
                    I::MarkPosition => {
                        let Value::Int(v) = self.pop() else {
                            return Err(Error::new("mark position must be a nonnegative integer"));
                        };
                        let v = usize::try_from(v).map_err(|_| {
                            Error::new("mark position must be a nonnegative integer")
                        })?;
                        self.marks.push(Mark::Position(v));
                    }
                }
            }
            Ok(())
        })();
        self.depth -= 1;
        result.map_err(|mut error: Error| {
            if error.offset == 0 {
                error.offset = self.template.spans[pc.saturating_sub(1)];
            }
            error
        })
    }
    fn macro_call(
        &mut self,
        id: u32,
        args: &[Value<'a>],
        kwargs: &[(&str, Value<'a>)],
        direct: bool,
    ) -> Result<Value<'a>> {
        let closure = &self.closures[id as usize];
        let scope = closure.scope;
        let mac = &self.template.macros[closure.definition as usize];
        if args.len() > mac.parameters.len() {
            return Err(Error::new("too many arguments to macro"));
        }
        self.enter();
        for (i, &slot) in mac.captures.iter().enumerate() {
            let value = if let Some(captured) = &self.closures[id as usize].captured {
                captured[i].clone()
            } else {
                self.lexical(slot, scope)
            };
            self.store(slot, value);
        }
        for (i, &slot) in mac.parameters.iter().enumerate() {
            let name = self.template.names[slot as usize].as_str();
            let value = if let Some(value) = args.get(i) {
                value.clone()
            } else if let Some((_, value)) = kwargs.iter().find(|(k, _)| *k == name) {
                value.clone()
            } else if let Some((_, pc)) = mac.defaults.iter().find(|(s, _)| *s == slot) {
                self.run(*pc)?;
                self.pop()
            } else {
                Value::Undefined
            };
            self.store(slot, value);
        }
        for (name, _) in kwargs {
            if !mac
                .parameters
                .iter()
                .any(|&s| self.template.names[s as usize] == *name)
            {
                return Err(Error::new(format!("unknown macro argument {name}")));
            }
        }
        if !direct {
            self.capture();
        }
        self.run(mac.entry)?;
        self.leave();
        Ok(if !direct {
            self.end_capture()
        } else {
            Value::Undefined
        })
    }
}

fn binary<'a>(op: Binary, a: Value<'a>, b: Value<'a>) -> Result<Value<'a>> {
    use Binary as B;
    match op {
        B::Eq => return Ok(Value::Bool(a.equals(&b))),
        B::Ne => return Ok(Value::Bool(!a.equals(&b))),
        B::In | B::NotIn => {
            let found = if let Some(text) = b.as_str() {
                text.contains(
                    a.as_str()
                        .ok_or_else(|| Error::new("string membership requires a string"))?,
                )
            } else if b.mapping() {
                a.as_str()
                    .is_some_and(|key| !matches!(b.attr(key), Value::Undefined))
            } else {
                b.iter()?.iter().any(|v| v.equals(&a))
            };
            return Ok(Value::Bool(found != matches!(op, B::NotIn)));
        }
        B::Concat => {
            let mut text = String::new();
            let mut notes = Notes::default();
            a.append(&mut text, &mut notes);
            b.append(&mut text, &mut notes);
            return Ok(Value::annotated(text, notes));
        }
        B::Add if a.as_str().is_some() && b.as_str().is_some() => {
            let mut text = String::new();
            let mut notes = Notes::default();
            a.append(&mut text, &mut notes);
            b.append(&mut text, &mut notes);
            return Ok(Value::annotated(text, notes));
        }
        B::Add if a.sequence() && b.sequence() && a.as_str().is_none() && b.as_str().is_none() => {
            let mut items = a.iter()?;
            items.extend(b.iter()?);
            return Ok(Value::list(items));
        }
        B::Mul if a.as_str().is_some() && b.integer().is_some() => {
            return Ok(ordinary_result(
                Value::string(
                    a.as_str()
                        .unwrap()
                        .repeat(b.integer().unwrap().max(0) as usize),
                ),
                || a.has_ordinary(),
            ));
        }
        B::Lt | B::Le | B::Gt | B::Ge => {
            let ordering = if let (Some(a), Some(b)) = (a.as_str(), b.as_str()) {
                Some(a.cmp(b))
            } else if let (Some(a), Some(b)) = (a.number(), b.number()) {
                a.partial_cmp(&b)
            } else {
                None
            };
            let ordering = ordering.ok_or_else(|| Error::new("cannot compare values"))?;
            return Ok(Value::Bool(match op {
                B::Lt => ordering.is_lt(),
                B::Le => ordering.is_le(),
                B::Gt => ordering.is_gt(),
                _ => ordering.is_ge(),
            }));
        }
        _ => {}
    }
    if let (Some(a), Some(b)) = (a.integer(), b.integer()) {
        let value = match op {
            B::Add => a.checked_add(b),
            B::Sub => a.checked_sub(b),
            B::Mul => a.checked_mul(b),
            B::FloorDiv if b != 0 => a.checked_div_euclid(b),
            B::Rem if b != 0 => a.checked_rem_euclid(b),
            B::Pow if b >= 0 => u32::try_from(b).ok().and_then(|b| a.checked_pow(b)),
            _ => None,
        };
        if let Some(value) = value {
            return Ok(Value::Int(value));
        }
    }
    let a = a
        .number()
        .ok_or_else(|| Error::new("arithmetic requires compatible numbers or sequences"))?;
    let b = b
        .number()
        .ok_or_else(|| Error::new("arithmetic requires compatible numbers or sequences"))?;
    if b == 0.0 && matches!(op, B::Div | B::FloorDiv | B::Rem) {
        return Err(Error::new("division by zero"));
    }
    Ok(Value::Float(match op {
        B::Add => a + b,
        B::Sub => a - b,
        B::Mul => a * b,
        B::Div => a / b,
        B::FloorDiv => (a / b).floor(),
        B::Rem => a - b * (a / b).floor(),
        B::Pow => a.powf(b),
        _ => unreachable!(),
    }))
}

fn slice<'a>(
    value: Value<'a>,
    begin: Value<'a>,
    end: Value<'a>,
    step: Value<'a>,
) -> Result<Value<'a>> {
    let n = value.len() as i64;
    let integer = |v: &Value<'_>, default| match v {
        Value::None => Ok(default),
        Value::Int(v) => Ok(*v),
        Value::UInt(v) => i64::try_from(*v).map_err(|_| Error::new("slice index overflow")),
        _ => Err(Error::new("slice indices must be integers")),
    };
    let step = integer(&step, 1)?;
    if step == 0 {
        return Err(Error::new("slice step cannot be zero"));
    }
    let bound = |v: &Value<'_>, default| -> Result<i64> {
        if matches!(v, Value::None) {
            return Ok(default);
        }
        let mut v = integer(v, default)?;
        if v < 0 {
            v += n;
        }
        Ok(if step < 0 {
            v.clamp(-1, n - 1)
        } else {
            v.clamp(0, n)
        })
    };
    let mut i = bound(&begin, if step < 0 { n - 1 } else { 0 })?;
    let end = bound(&end, if step < 0 { -1 } else { n })?;
    let mut items = Vec::new();
    while if step < 0 { i > end } else { i < end } {
        items.push(value.index(&Value::Int(i)));
        i = i
            .checked_add(step)
            .ok_or_else(|| Error::new("slice index overflow"))?;
    }
    if value.as_str().is_some() {
        let mut s = String::new();
        let mut notes = Notes::default();
        for v in items {
            v.append(&mut s, &mut notes);
        }
        Ok(Value::annotated(s, notes))
    } else {
        Ok(Value::list(items))
    }
}

#[cfg(not(windows))]
use libc::strftime;
// The libc crate declares no strftime for Windows; the C runtime provides it.
#[cfg(windows)]
unsafe extern "C" {
    fn strftime(s: *mut libc::c_char, max: libc::size_t, format: *const libc::c_char, tm: *const libc::tm) -> libc::size_t;
}

fn json_object_members(source: &str) -> Result<Vec<(String, serde_json::Value, String)>> {
    use serde::de::{MapAccess, Visitor};
    use serde::Deserializer;

    struct Members;
    impl<'de> Visitor<'de> for Members {
        type Value = Vec<(String, serde_json::Value, String)>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a JSON object")
        }

        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Self::Value, A::Error> {
            let mut members = Vec::new();
            while let Some((key, raw)) = map.next_entry::<String, Box<serde_json::value::RawValue>>()? {
                let value: serde_json::Value = serde_json::from_str(raw.get()).map_err(serde::de::Error::custom)?;
                members.push((key, value, raw.get().to_owned()));
            }
            Ok(members)
        }
    }

    let mut decoder = serde_json::Deserializer::from_str(source);
    let members = decoder.deserialize_map(Members).map_err(|error| Error::new(format!("invalid JSON object: {error}")))?;
    decoder.end().map_err(|error| Error::new(format!("invalid JSON object: {error}")))?;
    Ok(members)
}

/// Whether any operand of a builtin carries request-derived text.
fn any_ordinary<'a>(
    first: Option<&Value<'a>>,
    args: &[Value<'a>],
    kw: &[(&str, Value<'a>)],
) -> bool {
    first
        .into_iter()
        .chain(args)
        .chain(kw.iter().map(|(_, v)| v))
        .any(Value::has_ordinary)
}

/// Marks the result of a builtin ordinary as a whole when its operands carried request-derived
/// text. A result that holds no text is left alone, so `ordinary` is not evaluated for it.
fn ordinary_result<'a>(result: Value<'a>, ordinary: impl FnOnce() -> bool) -> Value<'a> {
    let text = matches!(
        result,
        Value::Str(_) | Value::String(_) | Value::List(_) | Value::Map(_)
    );
    if text && ordinary() {
        result.into_ordinary()
    } else {
        result
    }
}

/// Builtins that are `exact` produce characters that come unchanged from their operands, and keep
/// the operands' ordinary ranges, so they need no marking. Add a builtin to an `exact` list only
/// when that holds for every call; any other builtin marks its whole result ordinary.
fn function<'a>(name: &str, args: &[Value<'a>], kw: &[(&str, Value<'a>)]) -> Result<Value<'a>> {
    let exact = matches!(name, "namespace" | "dict");
    let result = function_value(name, args, kw)?;
    Ok(ordinary_result(result, || !exact && any_ordinary(None, args, kw)))
}

fn function_value<'a>(
    name: &str,
    args: &[Value<'a>],
    kw: &[(&str, Value<'a>)],
) -> Result<Value<'a>> {
    match name {
        "json_object_members" => {
            if args.len() != 1 || !kw.is_empty() {
                return Err(Error::new("json_object_members expects one JSON object string"));
            }
            let source = args[0].as_str().ok_or_else(|| Error::new("json_object_members expects a JSON object string"))?;
            Ok(Value::list(json_object_members(source)?.into_iter().map(|(key, value, raw)| {
                Value::list(vec![Value::string(key), Value::owned(value), Value::string(raw)])
            }).collect()))
        }
        "strftime_now" => {
            let format = args.first().and_then(Value::as_str).ok_or_else(|| Error::new("strftime_now requires a format string"))?;
            let format = std::ffi::CString::new(format).map_err(|_| Error::new("strftime_now format contains NUL"))?;
            let mut output = vec![0u8; 4096];
            let mut local = std::mem::MaybeUninit::<libc::tm>::uninit();
            let now = unsafe { libc::time(std::ptr::null_mut()) };
            let length = unsafe {
                #[cfg(not(windows))]
                if libc::localtime_r(&now, local.as_mut_ptr()).is_null() { return Err(Error::new("local time is unavailable")); }
                #[cfg(windows)]
                if libc::localtime_s(local.as_mut_ptr(), &now) != 0 { return Err(Error::new("local time is unavailable")); }
                strftime(output.as_mut_ptr().cast(), output.len(), format.as_ptr(), local.as_ptr())
            };
            if length == 0 && !format.as_bytes().is_empty() { return Err(Error::new("strftime_now output exceeds 4095 bytes")); }
            output.truncate(length);
            Ok(Value::string(String::from_utf8(output).map_err(|_| Error::new("strftime_now output is not UTF-8"))?))
        }
        "namespace" => {
            let mut pairs = if let Some(v) = args.first() {
                v.pairs()?
            } else {
                Vec::new()
            };
            pairs.extend(
                kw.iter()
                    .map(|(k, v)| (Value::string((*k).into()), v.clone())),
            );
            Ok(Value::Namespace(Rc::new(RefCell::new(pairs))))
        }
        "range" => {
            if args.is_empty() || args.len() > 3 {
                return Err(Error::new("range expects one to three arguments"));
            }
            let ints = args
                .iter()
                .map(|v| {
                    v.integer()
                        .ok_or_else(|| Error::new("range expects integers"))
                })
                .collect::<Result<Vec<_>>>()?;
            let (mut i, end, step) = match ints.as_slice() {
                [end] => (0, *end, 1),
                [start, end] => (*start, *end, 1),
                [start, end, step] => (*start, *end, *step),
                _ => unreachable!(),
            };
            if step == 0 {
                return Err(Error::new("range step cannot be zero"));
            }
            let mut items = Vec::new();
            while if step < 0 { i > end } else { i < end } {
                items.push(Value::Int(i));
                i = i
                    .checked_add(step)
                    .ok_or_else(|| Error::new("range overflow"))?;
            }
            Ok(Value::list(items))
        }
        "raise_exception" => Err(Error::new(
            args.first().map(Value::text).unwrap_or_default(),
        )),
        "dict" => Ok(Value::Map(Rc::new(
            kw.iter()
                .map(|(k, v)| (Value::string((*k).into()), v.clone()))
                .collect(),
        ))),
        _ => Err(Error::new(format!("unknown function {name}"))),
    }
}

fn test<'a>(name: &str, v: &Value<'a>, args: &[Value<'a>]) -> Result<bool> {
    Ok(match name {
        "defined" => !matches!(v, Value::Undefined),
        "undefined" => matches!(v, Value::Undefined),
        "none" => matches!(v, Value::None),
        "true" => matches!(v, Value::Bool(true)),
        "false" => matches!(v, Value::Bool(false)),
        "boolean" => matches!(v, Value::Bool(_)),
        "string" => v.as_str().is_some(),
        "mapping" => v.mapping(),
        "sequence" => v.sequence() || v.mapping(),
        "iterable" => v.iterable(),
        "number" => v.number().is_some(),
        "integer" => matches!(v, Value::Int(_) | Value::UInt(_)),
        "float" => matches!(v, Value::Float(_)),
        "sameas" => matches!((v, args.first()),
            (Value::Bool(true), Some(Value::Bool(true))) | (Value::Bool(false), Some(Value::Bool(false)))
            | (Value::None, Some(Value::None)) | (Value::Undefined, Some(Value::Undefined))),
        "equalto" | "eq" => args.first().is_some_and(|a| v.equals(a)),
        "odd" => v.integer().is_some_and(|v| v % 2 != 0),
        "even" => v.integer().is_some_and(|v| v % 2 == 0),
        _ => return Err(Error::new(format!("unknown test {name}"))),
    })
}

/// Text compared by `sort`, `dictsort` and `unique`: lowercased unless the filter is case sensitive.
fn folded(text: &str, case_sensitive: bool) -> String {
    if case_sensitive {
        text.to_string()
    } else {
        text.to_lowercase()
    }
}

fn filter<'a>(
    name: &str,
    v: Value<'a>,
    args: &[Value<'a>],
    kw: &[(&str, Value<'a>)],
    track_hints: bool,
) -> Result<Value<'a>> {
    let exact = matches!(
        name,
        "safe"
            | "default"
            | "d"
            | "sort"
            | "unique"
            | "list"
            | "map"
            | "first"
            | "last"
            | "join"
            | "items"
            | "dictsort"
    ) || matches!(name, "trim" | "string") && v.as_str().is_some();
    let operand = v.clone();
    let result = filter_value(name, v, args, kw, track_hints)?;
    Ok(ordinary_result(result, || !exact && any_ordinary(Some(&operand), args, kw)))
}

fn filter_value<'a>(
    name: &str,
    v: Value<'a>,
    args: &[Value<'a>],
    kw: &[(&str, Value<'a>)],
    track_hints: bool,
) -> Result<Value<'a>> {
    match name {
        "safe" => Ok(v),
        "default" | "d" => Ok(
            if matches!(v, Value::Undefined)
                || args.get(1).is_some_and(Value::truthy) && !v.truthy()
            {
                args.first().cloned().unwrap_or(Value::Str(""))
            } else {
                v
            },
        ),
        "length" | "count" => Ok(Value::Int(v.len() as i64)),
        "string" => Ok(if v.as_str().is_some() {
            v
        } else {
            Value::string(v.text())
        }),
        "trim" => {
            let chars = args.first().and_then(Value::as_str);
            let pred = |c: char| chars.map_or_else(|| c.is_whitespace(), |s| s.contains(c));
            let text = if let Some(s) = v.as_str() {
                s
            } else {
                return Ok(Value::string(v.text().trim_matches(pred).into()));
            };
            let trimmed = text.trim_matches(pred);
            if trimmed.len() == text.len() {
                Ok(v)
            } else {
                Ok(v.piece(trimmed, true))
            }
        }
        "capitalize" => {
            let text = v.text().to_lowercase();
            let mut chars = text.chars();
            Ok(Value::string(
                chars
                    .next()
                    .map(|c| c.to_uppercase().to_string() + chars.as_str())
                    .unwrap_or_default(),
            ))
        }
        "lower" => Ok(Value::string(v.text().to_lowercase())),
        "upper" => Ok(Value::string(v.text().to_uppercase())),
        "replace" => {
            let from = args
                .first()
                .ok_or_else(|| Error::new("replace requires two arguments"))?
                .text();
            let to = args
                .get(1)
                .ok_or_else(|| Error::new("replace requires two arguments"))?
                .text();
            let count = args.get(2).and_then(Value::integer).map(|n| n.max(0) as usize);
            let text = v.text();
            let output = match count {
                Some(count) => text.replacen(&from, &to, count),
                None => text.replace(&from, &to),
            };
            if v.hints().is_empty() || from.is_empty() {
                return Ok(Value::string(output));
            }
            let replacements: Vec<_> = text.match_indices(&from).take(count.unwrap_or(usize::MAX)).map(|(at, _)| at).collect();
            let hints = v.hints().iter().filter_map(|&end| {
                let mut position = end;
                for &at in &replacements {
                    if at < end && end < at + from.len() { return None; }
                    if at + from.len() <= end {
                        position = position + to.len() - from.len();
                    }
                }
                Some(position)
            }).collect();
            Ok(Value::annotated(output, Notes::hints(hints)))
        }
        "items" => Ok(Value::list(
            v.pairs()?
                .into_iter()
                .map(|(k, v)| Value::list(vec![k, v]))
                .collect(),
        )),
        "tojson" => {
            let kwargs = kw
                .iter()
                .map(|(k, v)| Ok(((*k).to_owned(), v.to_json()?)))
                .collect::<Result<Map<_, _>>>()?;
            let json = v.to_json()?;
            if !track_hints {
                return Ok(Value::string(
                    super::super::json::format_json(&json, &kwargs).map_err(Error::new)?,
                ));
            }
            let mut hints = Vec::new();
            v.json_hints(&json, &mut hints);
            let (text, positions) = super::super::json::format_json_hinted(&json, &kwargs, &hints)
                .map_err(Error::new)?;
            Ok(Value::annotated(text, Notes::hints(positions)))
        }
        "fromjson" => Ok(Value::owned(
            serde_json::from_str(
                v.as_str()
                    .ok_or_else(|| Error::new("fromjson requires a string"))?,
            )
            .map_err(|e| Error::new(e.to_string()))?,
        )),
        "unique" => {
            if !args.is_empty() {
                return Err(Error::new("unique accepts only keyword arguments"));
            }
            let option = |name: &str| kw.iter().find(|(k, _)| *k == name).map(|(_, v)| v);
            let case_sensitive = option("case_sensitive").is_some_and(|v| v.truthy());
            let attr = option("attribute").and_then(Value::as_str);
            let mut seen = Vec::<Value>::new();
            let mut items = Vec::new();
            for item in v.iter()? {
                let key = attr.map_or_else(|| item.clone(), |k| item.attr(k));
                let key = match key.as_str() {
                    Some(text) => Value::string(folded(text, case_sensitive)),
                    None => key,
                };
                if !seen.iter().any(|value| value.equals(&key)) {
                    seen.push(key);
                    items.push(item);
                }
            }
            Ok(Value::list(items))
        }
        "sort" => {
            let mut items = v.iter()?;
            let attr = kw
                .iter()
                .find(|(k, _)| *k == "attribute")
                .and_then(|(_, v)| v.as_str());
            let reverse = kw
                .iter()
                .find(|(k, _)| *k == "reverse")
                .map(|(_, v)| v.truthy())
                .or_else(|| args.first().map(Value::truthy))
                .unwrap_or(false);
            let case_sensitive = kw
                .iter()
                .find(|(k, _)| *k == "case_sensitive")
                .is_some_and(|(_, v)| v.truthy());
            items.sort_by(|a, b| {
                let a = attr.map_or_else(|| a.clone(), |k| a.attr(k));
                let b = attr.map_or_else(|| b.clone(), |k| b.attr(k));
                let order = if let (Some(a), Some(b)) = (a.number(), b.number()) {
                    a.partial_cmp(&b).unwrap_or(std::cmp::Ordering::Equal)
                } else {
                    folded(&a.text(), case_sensitive).cmp(&folded(&b.text(), case_sensitive))
                };
                if reverse { order.reverse() } else { order }
            });
            Ok(Value::list(items))
        }
        "dictsort" => {
            if !args.is_empty() {
                return Err(Error::new("dictsort accepts only keyword arguments"));
            }
            let option = |name: &str| kw.iter().find(|(k, _)| *k == name).map(|(_, v)| v.clone());
            let case_sensitive = option("case_sensitive").is_some_and(|v| v.truthy());
            let by_value = match option("by") {
                None => false,
                Some(by) => match by.as_str() {
                    Some("key") => false,
                    Some("value") => true,
                    _ => return Err(Error::new("dictsort by must be 'key' or 'value'")),
                },
            };
            let reverse = option("reverse").is_some_and(|v| v.truthy());
            let mut pairs = v.pairs()?;
            pairs.sort_by(|(ak, av), (bk, bv)| {
                let order = if by_value {
                    if let (Some(a), Some(b)) = (av.number(), bv.number()) {
                        a.partial_cmp(&b).unwrap_or(std::cmp::Ordering::Equal)
                    } else {
                        folded(&av.text(), case_sensitive).cmp(&folded(&bv.text(), case_sensitive))
                    }
                } else {
                    folded(&ak.text(), case_sensitive).cmp(&folded(&bk.text(), case_sensitive))
                };
                if reverse { order.reverse() } else { order }
            });
            Ok(Value::list(
                pairs
                    .into_iter()
                    .map(|(k, v)| Value::list(vec![k, v]))
                    .collect(),
            ))
        }
        "join" => {
            let sep = args.first().cloned().unwrap_or(Value::Str(""));
            let mut text = String::new();
            let mut notes = Notes::default();
            for (i, v) in v.iter()?.iter().enumerate() {
                if i != 0 {
                    sep.append(&mut text, &mut notes);
                }
                v.append(&mut text, &mut notes);
            }
            // Checkpoint hints follow only text that is emitted or trimmed whole.
            notes.hints.clear();
            Ok(Value::annotated(text, notes))
        }
        "list" => Ok(Value::list(v.iter()?)),
        "map" => {
            let attr_kw = kw.iter().find(|(k, _)| *k == "attribute").map(|(_, v)| v);
            if let Some(attr) = attr_kw {
                if !args.is_empty() {
                    return Err(Error::new(
                        "map accepts either a filter name or attribute=, not both",
                    ));
                }
                if kw
                    .iter()
                    .any(|(k, _)| !matches!(*k, "attribute" | "default"))
                {
                    return Err(Error::new(
                        "map(attribute=...) accepts only attribute and default keyword arguments",
                    ));
                }
                let default = kw.iter().find(|(k, _)| *k == "default").map(|(_, v)| v);
                let items = v.iter()?;
                let mut out = Vec::with_capacity(items.len());
                if let Some(path) = attr.as_str() {
                    if path.is_empty() {
                        return Err(Error::new("map attribute must be nonempty"));
                    }
                    for item in items {
                        let mut current = item;
                        for segment in path.split('.') {
                            if matches!(current, Value::Undefined) {
                                break;
                            }
                            let next = current.attr(segment);
                            current = if matches!(next, Value::Undefined) {
                                if let Ok(index) = segment.parse::<i64>() {
                                    current.index(&Value::Int(index))
                                } else {
                                    next
                                }
                            } else {
                                next
                            };
                        }
                        if matches!(current, Value::Undefined)
                            && let Some(fallback) = default
                        {
                            out.push(fallback.clone());
                        } else {
                            out.push(current);
                        }
                    }
                } else if let Some(index) = attr.integer() {
                    for item in items {
                        let current = item.index(&Value::Int(index));
                        if matches!(current, Value::Undefined)
                            && let Some(fallback) = default
                        {
                            out.push(fallback.clone());
                        } else {
                            out.push(current);
                        }
                    }
                } else {
                    return Err(Error::new("map attribute must be a string or integer"));
                }
                Ok(Value::list(out))
            } else {
                let filter_name = args
                    .first()
                    .and_then(Value::as_str)
                    .ok_or_else(|| Error::new("map requires a filter name or attribute"))?;
                let items = v.iter()?;
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(filter(filter_name, item, &args[1..], kw, track_hints)?);
                }
                Ok(Value::list(out))
            }
        }
        "first" => Ok(v.index(&Value::Int(0))),
        "last" => Ok(v.index(&Value::Int(-1))),
        "int" => Ok(Value::Int(
            v.integer()
                .or_else(|| v.as_str().and_then(|v| v.parse().ok()))
                .unwrap_or(0),
        )),
        _ => Err(Error::new(format!("unknown filter {name}"))),
    }
}

fn method<'a>(
    name: &str,
    v: Value<'a>,
    args: &[Value<'a>],
    kw: &[(&str, Value<'a>)],
) -> Result<Value<'a>> {
    let exact = matches!(
        name,
        "get"
            | "items"
            | "keys"
            | "values"
            | "strip"
            | "lstrip"
            | "rstrip"
            | "split"
            | "rsplit"
            | "format"
    );
    let operand = v.clone();
    let result = method_value(name, v, args, kw)?;
    Ok(ordinary_result(result, || !exact && any_ordinary(Some(&operand), args, kw)))
}

fn method_value<'a>(
    name: &str,
    v: Value<'a>,
    args: &[Value<'a>],
    kw: &[(&str, Value<'a>)],
) -> Result<Value<'a>> {
    if v.mapping() {
        return match name {
            "items" => filter("items", v, args, kw, false),
            "keys" => Ok(Value::list(v.iter()?)),
            "values" => Ok(Value::list(
                v.pairs()?.into_iter().map(|(_, v)| v).collect(),
            )),
            "get" => {
                let key = args
                    .first()
                    .ok_or_else(|| Error::new("get requires a key"))?;
                let value = v.index(key);
                Ok(if matches!(value, Value::Undefined) {
                    args.get(1).cloned().unwrap_or(Value::None)
                } else {
                    value
                })
            }
            _ => Err(Error::new(format!("unknown map method {name}"))),
        };
    }
    if matches!(v, Value::Array(_) | Value::List(_)) {
        if !kw.is_empty() {
            return Err(Error::new(format!(
                "sequence method {name} does not accept keyword arguments"
            )));
        }
        let items = v.iter()?;
        return match name {
            "count" => {
                if args.len() != 1 {
                    return Err(Error::new("count requires one argument"));
                }
                let count = items.iter().filter(|item| item.equals(&args[0])).count();
                Ok(Value::Int(count as i64))
            }
            "index" => {
                if args.is_empty() || args.len() > 3 {
                    return Err(Error::new("index requires one to three arguments"));
                }
                let (start, stop) = sequence_bounds(items.len(), args.get(1), args.get(2))?;
                let found = items[start..stop]
                    .iter()
                    .position(|item| item.equals(&args[0]))
                    .ok_or_else(|| Error::new("value is not in list"))?;
                Ok(Value::Int((start + found) as i64))
            }
            _ => Err(Error::new(format!("unknown sequence method {name}"))),
        };
    }
    let text = v
        .as_str()
        .ok_or_else(|| Error::new(format!("unknown method {name}")))?;
    let argument = |i: usize| {
        args.get(i)
            .and_then(Value::as_str)
            .ok_or_else(|| Error::new(format!("{name} requires string arguments")))
    };
    match name {
        "startswith" => Ok(Value::Bool(text.starts_with(argument(0)?))),
        "endswith" => Ok(Value::Bool(text.ends_with(argument(0)?))),
        "strip" | "lstrip" | "rstrip" => {
            let chars = args.first().and_then(Value::as_str);
            let pred = |c: char| chars.map_or_else(|| c.is_whitespace(), |s| s.contains(c));
            let trimmed = match name {
                "lstrip" => text.trim_start_matches(pred),
                "rstrip" => text.trim_end_matches(pred),
                _ => text.trim_matches(pred),
            };
            Ok(v.piece(trimmed, false))
        }
        "split" | "rsplit" => {
            let limit = args
                .get(1)
                .and_then(Value::integer)
                .filter(|n| *n >= 0)
                .map(|n| n as usize + 1)
                .unwrap_or(usize::MAX);
            let parts: Vec<_> = if args.is_empty() || matches!(args[0], Value::None) {
                text.split_whitespace()
                    .map(|s| v.piece(s, false))
                    .collect()
            } else {
                let sep = argument(0)?;
                if sep.is_empty() {
                    return Err(Error::new("empty separator"));
                }
                if name == "rsplit" {
                    let mut items: Vec<_> = text
                        .rsplitn(limit, sep)
                        .map(|s| v.piece(s, false))
                        .collect();
                    items.reverse();
                    items
                } else {
                    text.splitn(limit, sep)
                        .map(|s| v.piece(s, false))
                        .collect()
                }
            };
            Ok(Value::list(parts))
        }
        "replace" | "lower" | "upper" | "capitalize" => filter(name, v, args, kw, false),
        "count" => {
            if !kw.is_empty() || args.is_empty() || args.len() > 3 {
                return Err(Error::new("count requires one to three positional arguments"));
            }
            let needle = argument(0)?;
            let char_len = text.chars().count();
            let (start, stop) = sequence_bounds(char_len, args.get(1), args.get(2))?;
            let sub = char_slice(text, start, stop);
            let count = if needle.is_empty() {
                (stop - start) + 1
            } else {
                sub.matches(needle).count()
            };
            Ok(Value::Int(count as i64))
        }
        "index" => {
            if !kw.is_empty() || args.is_empty() || args.len() > 3 {
                return Err(Error::new("index requires one to three positional arguments"));
            }
            let needle = argument(0)?;
            let char_len = text.chars().count();
            let (start, stop) = sequence_bounds(char_len, args.get(1), args.get(2))?;
            let sub = char_slice(text, start, stop);
            let byte_pos = sub
                .find(needle)
                .ok_or_else(|| Error::new("substring not found"))?;
            Ok(Value::Int((start + sub[..byte_pos].chars().count()) as i64))
        }
        "format" => format_string(&v, text, args, kw),
        _ => Err(Error::new(format!("unknown string method {name}"))),
    }
}

fn sequence_bounds(
    len: usize,
    start: Option<&Value<'_>>,
    stop: Option<&Value<'_>>,
) -> Result<(usize, usize)> {
    let n = len as i64;
    let resolve = |arg: Option<&Value<'_>>, default: i64| -> Result<usize> {
        let Some(val) = arg else {
            return Ok(default as usize);
        };
        if matches!(val, Value::None) {
            return Ok(default as usize);
        }
        let raw = val
            .integer()
            .ok_or_else(|| Error::new("slice indices must be integers"))?;
        let adjusted = if raw < 0 { raw.saturating_add(n) } else { raw };
        Ok(adjusted.clamp(0, n) as usize)
    };
    let start = resolve(start, 0)?;
    let stop = resolve(stop, n)?.max(start);
    Ok((start, stop))
}

fn char_slice(text: &str, start: usize, stop: usize) -> &str {
    let byte_start = text
        .char_indices()
        .nth(start)
        .map_or(text.len(), |(byte, _)| byte);
    let byte_stop = text
        .char_indices()
        .nth(stop)
        .map_or(text.len(), |(byte, _)| byte);
    &text[byte_start..byte_stop]
}

fn format_string<'a>(
    template: &Value<'a>,
    text: &str,
    args: &[Value<'a>],
    kw: &[(&str, Value<'a>)],
) -> Result<Value<'a>> {
    let mut out = String::with_capacity(text.len());
    let mut notes = Notes::default();
    let bytes = text.as_bytes();
    let mut cursor = 0usize;
    let mut literal_start = 0usize;
    let mut next_positional = 0usize;
    let mut used_auto = false;
    let mut used_manual = false;

    let flush = |from: usize, to: usize, out: &mut String, notes: &mut Notes| {
        if from < to {
            template.piece(&text[from..to], false).append(out, notes);
        }
    };

    while cursor < bytes.len() {
        match bytes[cursor] {
            b'{' => {
                if bytes.get(cursor + 1) == Some(&b'{') {
                    flush(literal_start, cursor + 1, &mut out, &mut notes);
                    cursor += 2;
                    literal_start = cursor;
                    continue;
                }
                flush(literal_start, cursor, &mut out, &mut notes);
                let field_start = cursor + 1;
                let Some(rel_end) = text[field_start..].find('}') else {
                    return Err(Error::new("unmatched '{' in format string"));
                };
                let field = &text[field_start..field_start + rel_end];
                if field.contains('{')
                    || field.contains(':')
                    || field.contains('!')
                    || field.contains('.')
                    || field.contains('[')
                    || field.contains(']')
                {
                    return Err(Error::new(format!("unsupported format field {{{field}}}")));
                }
                let value = if field.is_empty() {
                    if used_manual {
                        return Err(Error::new(
                            "cannot switch from manual field numbering to automatic field numbering",
                        ));
                    }
                    used_auto = true;
                    let idx = next_positional;
                    next_positional += 1;
                    args.get(idx)
                        .ok_or_else(|| Error::new(format!("format argument {idx} out of range")))?
                } else if field.bytes().all(|b| b.is_ascii_digit()) {
                    let idx = field
                        .parse::<usize>()
                        .map_err(|_| Error::new(format!("format argument {field} out of range")))?;
                    if used_auto {
                        return Err(Error::new(
                            "cannot switch from automatic field numbering to manual field numbering",
                        ));
                    }
                    used_manual = true;
                    args.get(idx)
                        .ok_or_else(|| Error::new(format!("format argument {idx} out of range")))?
                } else {
                    kw.iter()
                        .rev()
                        .find(|(k, _)| *k == field)
                        .map(|(_, val)| val)
                        .ok_or_else(|| Error::new(format!("missing format key {field}")))?
                };
                value.append(&mut out, &mut notes);
                cursor = field_start + rel_end + 1;
                literal_start = cursor;
            }
            b'}' => {
                if bytes.get(cursor + 1) == Some(&b'}') {
                    flush(literal_start, cursor + 1, &mut out, &mut notes);
                    cursor += 2;
                    literal_start = cursor;
                } else {
                    return Err(Error::new("single '}' encountered in format string"));
                }
            }
            _ => cursor += 1,
        }
    }
    flush(literal_start, bytes.len(), &mut out, &mut notes);
    Ok(Value::annotated(out, notes))
}
