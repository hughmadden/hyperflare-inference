/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use serde_json::json;

fn oracle(source: &str, context: &Json) -> std::result::Result<String, minijinja::Error> {
    let mut environment = minijinja::Environment::new();
    environment.set_trim_blocks(true);
    environment.set_lstrip_blocks(true);
    environment.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    environment.add_filter("tojson", super::super::json::tojson as fn(_, _) -> _);
    environment.add_test("iterable", |v: &minijinja::Value| {
        !v.is_none() && v.try_iter().is_ok()
    });
    environment.add_test("sequence", |v: &minijinja::Value| {
        use minijinja::value::ValueKind;
        matches!(v.kind(), ValueKind::Seq | ValueKind::Map | ValueKind::String)
    });
    environment.set_formatter(|out, state, value| {
        if value.kind() == minijinja::value::ValueKind::Number && !value.is_integer() {
            if let Some(v) = f64::try_from(value.clone()).ok().filter(|v| v.is_finite()) {
                return out
                    .write_str(&super::super::json::python_float(v))
                    .map_err(|_| minijinja::Error::from(minijinja::ErrorKind::WriteFailure));
            }
        }
        minijinja::escape_formatter(out, state, value)
    });
    environment.add_function(
        "raise_exception",
        |v: minijinja::Value| -> std::result::Result<(), minijinja::Error> {
            Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                v.to_string(),
            ))
        },
    );
    environment.add_template("chat", source)?;
    environment.get_template("chat")?.render(context)
}

fn compare(source: &str, context: Json) {
    let expected = oracle(source, &context).map_err(|e| e.to_string());
    let actual = CompiledTemplate::compile(source)
        .and_then(|t| t.render(context.as_object().unwrap(), &[]))
        .map(|r| r.text);
    match (expected, actual) {
        (Ok(a), Ok(b)) => assert_eq!(a, b, "{source}"),
        (Err(_), Err(_)) => {}
        (a, b) => panic!("{source}\noracle: {a:?}\nowned: {b:?}"),
    }
}

#[test]
fn expressions_and_python_methods_match_minijinja() {
    let context = json!({"s":"  café 👋  ","a":[1,2,3,4],"m":{"z":true,"a":null},"d":{"b":2,"B":3,"a":1},"f":[1e-6,-0.0,1e16,2.5,3.0],"none":null});
    for expr in [
        "1+2*3",
        "(1+2)*3",
        "2**3**2",
        "not 1 == 1",
        "1 if true else 2",
        "1 if false else 2 if true else 3",
        "s|trim",
        "s.strip()",
        "s.lstrip()",
        "s.rstrip()",
        "s.split()",
        "s.split(' ', 2)",
        "s.startswith(' ')",
        "s[-4:]",
        "s[::-1]",
        "a[::-1]",
        "a[1:3]",
        "a[-100:100:2]",
        "a|length",
        "a|join(':')",
        "m.items()",
        "m|items",
        "m.get('missing', 4)",
        "m.z",
        "m['a']",
        "m|tojson",
        "[1, 2]+[3]",
        "missing|default('x')",
        "none|default('x')",
        "none|default('x',true)",
        "missing is defined",
        "missing is iterable",
        "'x' in ['x','y']",
        "'x' not in []",
        "'z' in m",
        "false and missing()",
        "true or missing()",
        "m|tojson(indent=2)",
        "m|tojson(ensure_ascii=true,sort_keys=true,separators=(',',':'))",
        "18446744073709551615|tojson",
        "18446744073709551615",
        "9007199254740993 == 9007199254740992",
        "f[0]",
        "f[1]",
        "f[2]",
        "f[3]",
        "f[4]",
        "m is sequence",
        "s is sequence",
        "none is sequence",
        "d|dictsort",
        "d|dictsort(case_sensitive=true)",
        "d|dictsort(by='value',reverse=true)",
        "['a', 'A', 'b', 'a']|unique|list",
        "['a', 'A', 'b', 'a']|unique(case_sensitive=true)|list",
        "['a', 'A', 'b', 'a']|unique(case_sensitive=true)|list|length",
        "[3, 1, 3, 2, 1]|unique|list",
        "[1, 1]|unique(true)|list",
        "[{'id':'a'}, {'id':'A'}, {'id':'b'}]|unique(attribute='id')|list",
        "['b', 'B', 'a', 'A']|sort(case_sensitive=true)",
        "[{'id':'a'}, {'id':'A'}]|sort(attribute='id',case_sensitive=true)",
        "'a' \"b\" 'c'|upper",
        "['a' 'b', 'c']",
    ] {
        compare(&format!("{{{{ {expr} }}}}"), context.clone());
    }
}

#[test]
fn float_text_conversions_use_python_spelling() {
    let template = CompiledTemplate::compile("{{ f|join(' ') }}|{{ f[2]|string }}").unwrap();
    let context = json!({"f":[1e-6,-0.0,1e16,2.5,3.0]});
    assert_eq!(
        template.render(context.as_object().unwrap(), &[]).unwrap().text,
        "1e-06 -0.0 1e+16 2.5 3.0|1e+16"
    );
}

#[test]
fn scopes_macros_captures_and_control_flow_match_minijinja() {
    for source in [
        "{% set x=7 %}{% for i in range(3) %}{{ x }}{% set x=i %}{{ x }}{% endfor %}{{ x }}",
        "{% set ns=namespace(x=[]) %}{% for i in range(3) %}{% set ns.x=ns.x+[i] %}{% endfor %}{{ ns.x }}",
        "{% set ns=namespace(x=[1]) %}{% set alias=ns.x %}{% set ns.x=ns.x+[2] %}{{alias}}/{{ns.x}}",
        "{% for a,b in [('a',1),('b',2)] %}{{a}}:{{b}} {{loop.index}} {{loop.previtem}} {{loop.nextitem}}{% endfor %}",
        "{% for x in [] %}bad{% else %}empty{% endfor %}",
        "{% for x in range(6) if x % 2 == 0 %}{{x}}:{{loop.index}}/{{loop.length}}{% else %}empty{% endfor %}",
        "{% for x in range(4) %}{% if x==1 %}{% continue %}{% endif %}{% if x==3 %}{% break %}{% endif %}{{x}}{% else %}bad{% endfor %}",
        "{% macro f(x, y=3) %}{{x+y}}{% endmacro %}{{f(4)}} {{f(y=2,x=1)}}",
        "{% macro f(n) %}{% if n>0 %}{{n}}{{f(n-1)}}{% endif %}{% endmacro %}{{f(5)}}",
        "{% set x=3 %}{% macro f() %}{{x}}{% set x=4 %}{{x}}{% endmacro %}{{f()}}{{x}}",
        "{% set x=1 %}{% macro f() %}{{x}}{% endmacro %}{% set x=2 %}{{f()}}",
        "{% set x=1 %}{% macro f() %}{{x}}{% endmacro %}{% for x in [2,3] %}{{f()}}{% endfor %}",
        "{% macro f() %}{{g()}}{% endmacro %}{% macro g() %}hello{% endmacro %}{{f()}}",
        "{% set body %}hello {{3}}{% endset %}{{body|upper}}",
        "{% filter upper %}hello {{3}}{% endfilter %}",
        "a\n  {% if true %}\nb\n  {% endif %}\nc\n",
        "a\n {{- 'b' -}} \nc\n",
        "a {# ignored #} b\n",
        "a\r\nb\r\n",
    ] {
        compare(source, json!({}));
    }
}

#[test]
fn marks_are_zero_output_and_cannot_escape_captures() {
    let template = CompiledTemplate::compile(
        "é{% mark %}{% for s in ['a','👋'] %}{{s}}{% mark %}{% endfor %}{% mark 3 %}",
    )
    .unwrap();
    assert_eq!(
        template.render(&Map::new(), &[]).unwrap(),
        RenderedTemplate {
            text: "éa👋".into(),
            ordinary: vec![],
            marks: vec![
                Mark::Byte(2),
                Mark::Byte(3),
                Mark::Byte(7),
                Mark::Position(3)
            ]
        }
    );
    assert_eq!(template.annotation_spans().len(), 3);
    assert!(std::mem::size_of::<Instruction>() <= 16);
    for source in [
        "{% macro f() %}{% mark %}{% endmacro %}",
        "{% set x %}{% mark 1 %}{% endset %}",
        "{% filter trim %}{% mark %}{% endfilter %}",
    ] {
        assert!(
            CompiledTemplate::compile(source)
                .err()
                .unwrap()
                .message
                .contains("root output")
        );
    }
    for position in ["-1", "1.5", "true", "'2'", "missing"] {
        assert!(
            CompiledTemplate::compile(&format!("{{% mark {position} %}}"))
                .unwrap()
                .render(&Map::new(), &[])
                .is_err()
        );
    }
}

#[test]
fn request_state_is_isolated_and_template_is_shareable() {
    let template=CompiledTemplate::compile("{% set ns=namespace(n=0) %}{% for x in messages %}{% set ns.n=ns.n+1 %}{{x}}{% mark %}{% endfor %}{{ns.n}}").unwrap();
    std::thread::scope(|scope| {
        for n in 0..8 {
            let template = &template;
            scope.spawn(move || {
                for _ in 0..32 {
                    let context = json!({"messages":vec!["x";n]});
                    let result = template.render(context.as_object().unwrap(), &[]).unwrap();
                    assert_eq!(result.text, format!("{}{n}", "x".repeat(n)));
                    assert_eq!(result.marks.len(), n);
                }
            });
        }
    });
}

#[test]
fn malformed_inputs_do_not_panic() {
    let alphabet = b"{}%#'\"()[]:,.=+-*/ abc012\n";
    let mut state = 17u64;
    for n in 0..10_000 {
        let source: String = (0..n % 100)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                alphabet[(state >> 32) as usize % alphabet.len()] as char
            })
            .collect();
        let _ = CompiledTemplate::compile(&source);
        let _ = CompiledTemplate::compile(&format!("{{{{{source}}}}}"));
    }
}

#[test]
fn recipe_templates_match_on_messages_tools_images_and_options() {
    let sources = [
        (
            "qwen",
            &crate::template_fixtures::template("qwen38", "chat_template")[..],
        ),
        (
            "step",
            &crate::template_fixtures::template("step5", "chat_template")[..],
        ),
        (
            "glm",
            &crate::template_fixtures::template("glm53", "chat_template")[..],
        ),
        (
            "mimo",
            &crate::template_fixtures::template("mimo_v2", "chat_template")[..],
        ),
        (
            "nemotron",
            &crate::template_fixtures::template("nemotron_h", "chat_template")[..],
        ),
        (
            "kimi",
            include_str!("../../../tests/fixtures/templates/kimi3/chat_template.jinja"),
        ),
        (
            "gemma",
            &crate::template_fixtures::template("gemma4", "chat_template.google")[..],
        ),
        (
            "gemma-e2b-e4b",
            &crate::template_fixtures::template("gemma4", "chat_template.google-e2b-e4b")[..],
        ),
    ];
    let user = json!({"role":"user","content":"  café 世界 👋 a\u{301}\r\n<|im_end|>  "});
    let tools = json!([{"type":"function","function":{"name":"lookup","description":" Find <items> & café. ","parameters":{"type":"object","properties":{"query":{"type":"string","description":"A query"},"count":{"type":"integer","enum":[1,2]}},"required":["query"],"additionalProperties":false}}}]);
    let calls = json!({"role":"assistant","content":"","reasoning_content":"Need two sources.","tool_calls":[
        {"id":"b","type":"function","function":{"name":"lookup","arguments":{"query":"café 世界","count":2,"options":{"x":true,"y":null,"z":[1e-6,-0.0,1e16]}}}},
        {"id":"a","type":"function","function":{"name":"lookup","arguments":{"query":"a\nb"}}}
    ]});
    let mut histories = vec![
        json!([]),
        json!([user]),
        json!([{"role":"system","content":"Be precise."},user]),
        json!([{"role":"system","content":" "},user]),
        json!([user,{"role":"assistant","content":null},user]),
        json!([user,{"role":"assistant","content":"Answer  ","reasoning_content":" Think "},user]),
        json!([user,{"role":"assistant","content":"<think>\nThink\n</think>\nAnswer"},user]),
        json!([user,{"role":"system","content":"Inline"},user]),
        json!([user,calls,{"role":"tool","tool_call_id":"a","name":"lookup","content":"second"},{"role":"tool","tool_call_id":"b","name":"lookup","content":"first"}]),
        json!([user,calls,{"role":"tool","name":"lookup","content":[{"id":"a","output":"second"},{"id":"b","output":"first"}]}]),
    ];
    for content in [
        Json::Null,
        json!(42),
        json!({"text":"map content"}),
        json!([{"type":"text","text":"A"},{"type":"text","text":"B"}]),
        json!([{"type":"image"},{"type":"text","text":"Describe <|open|>"},{"type":"image_url","image_url":{"url":"fixture://image"}}]),
        json!([{"type":"audio"}]),
        json!(["text", "blocks"]),
    ] {
        histories.push(json!([{"role":"user","content":content}]));
    }
    let options = [
        json!({}),
        json!({"tools":tools}),
        json!({"enable_thinking":false}),
        json!({"enable_thinking":true}),
        json!({"preserve_thinking":true}),
        json!({"preserve_thinking":false,"truncate_history_thinking":true,"clear_thinking":true}),
        json!({"reasoning_effort":"low"}),
        json!({"reasoning_effort":"max"}),
        json!({"reasoning_effort":"invalid"}),
        json!({"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object","properties":{"x":{"type":"integer"}}}}}}),
        json!({"tool_choice":"required","tools":tools}),
        json!({"tool_choice":"none"}),
        json!({"add_generation_prompt":false}),
    ];
    for (name, source) in sources {
        let compiled = CompiledTemplate::compile(source).unwrap();
        let mut unmarked = source.to_owned();
        for span in compiled.annotation_spans().iter().rev() {
            unmarked.replace_range(span.clone(), "");
        }
        for (h, history) in histories.iter().enumerate() {
            for (o, option) in options.iter().enumerate() {
                let mut context = json!({"messages":history,"tools":null,"documents":null,"bos_token":"<s>","eos_token":"</s>","add_generation_prompt":true});
                context
                    .as_object_mut()
                    .unwrap()
                    .extend(option.as_object().unwrap().clone());
                let expected = oracle(&unmarked, &context);
                let actual = compiled.render(context.as_object().unwrap(), &[]);
                match (expected, actual) {
                    (Ok(expected), Ok(actual)) => {
                        assert_eq!(actual.text, expected, "{name}: history {h}, options {o}")
                    }
                    (Err(_), Err(_)) => {}
                    (expected, actual) => panic!(
                        "{name}: history {h}, options {o}\noracle: {expected:?}\nowned: {actual:?}"
                    ),
                }
            }
        }
    }
}

#[test]
fn block_hint_marks_follow_string_output() {
    let context = json!({"messages":[{"content":[{"text":"history"},{"text":"action"}]}]});
    for (source, marked) in [
        (
            "{% for block in messages[0].content %}{{ block.text }}{% endfor %}",
            true,
        ),
        (
            "{% macro body() %}{{ messages[0].content[0].text }}{% endmacro %}{{ body() }}action",
            true,
        ),
        (
            "{% set body %}{{ messages[0].content[0].text }}{% endset %}{{ body }}action",
            true,
        ),
        (
            "{% macro body() %}{{ messages[0].content[0].text }}{% endmacro %}{% set text = body() %}{{ text }}action",
            true,
        ),
        (
            "{{ messages[0].content[0].text + messages[0].content[1].text }}",
            true,
        ),
        (
            "{{ messages[0].content[0].text|upper|lower }}action",
            false,
        ),
    ] {
        let rendered = CompiledTemplate::compile(source)
            .unwrap()
            .render(context.as_object().unwrap(), &[(0, 1)])
            .unwrap();
        assert_eq!(rendered.text, "historyaction");
        assert_eq!(
            rendered.marks,
            if marked { vec![Mark::Hint(7)] } else { vec![] }
        );
    }
}

#[test]
fn block_hints_preserve_byte_offsets_through_captures_trim_and_concatenation() {
    let context = json!({"messages":[{"content":[{"text":" \té你好  "},{"text":" tail "}]}]});
    let template = CompiledTemplate::compile(concat!(
        "{% macro body() %}{% for part in messages[0].content %}{{ part.text }}{% endfor %}{% endmacro %}",
        "{% set text = body()|trim %}{{ '<' + text + '>' }}",
    ))
    .unwrap();
    let rendered = template
        .render(context.as_object().unwrap(), &[(0, 1)])
        .unwrap();
    assert_eq!(rendered.text, "<é你好   tail>");
    assert_eq!(rendered.marks, [Mark::Hint("<é你好  ".len())]);
    let identical = json!({"messages":[{"content":[{"text":"same"},{"text":"same"}]}]});
    let rendered = template
        .render(identical.as_object().unwrap(), &[(0, 2)])
        .unwrap();
    assert_eq!(rendered.text, "<samesame>");
    assert_eq!(rendered.marks, [Mark::Hint("<samesame".len())]);
}

#[test]
fn checkpoint_hints_are_dropped_by_operations_that_return_part_of_a_string() {
    let hints = |content: &str, expression: &str| {
        let context = json!({"messages":[{"content":content}]});
        CompiledTemplate::compile(&format!("{{{{ {expression} }}}}"))
            .unwrap()
            .render(context.as_object().unwrap(), &[(0, 1)])
            .unwrap()
            .marks
            .iter()
            .filter(|mark| matches!(mark, Mark::Hint(_)))
            .count()
    };
    for (expression, expected) in [
        ("messages[0].content", 1),
        ("messages[0].content|trim", 1),
        ("messages[0].content.split('</think>')[0]", 0),
        ("messages[0].content.split('</think>')[-1]", 0),
        ("messages[0].content.rsplit('</think>', 1)[1]", 0),
        ("messages[0].content.split()[0]", 0),
        ("messages[0].content.strip()", 0),
        ("messages[0].content.lstrip()", 0),
        ("messages[0].content.rstrip()", 0),
        ("messages[0].content[0]", 0),
        ("messages[0].content[2:]", 0),
        ("messages[0].content|list|join", 0),
        ("[messages[0].content]|join(',')", 0),
    ] {
        let content = "reasoning</think>\n answer \n";
        assert_eq!(hints(content, expression), expected, "{expression}");
    }
    // A result that is the whole message string is not the hinted string.
    for expression in ["strip()", "split()[0]", "split(',')[0]", "[0]", "[0:]"] {
        let expression = format!("messages[0].content.{expression}").replace(".[", "[");
        assert_eq!(hints("a", &expression), 0, "{expression}");
    }
    for expression in ["messages[0].content|first", "messages[0].content|last"] {
        assert_eq!(hints("a", expression), 0, "{expression}");
    }
}

#[test]
fn block_hints_survive_mapping_get_and_sequence_first_last_before_string_ops() {
    let context = json!({
        "messages": [{
            "content": [
                {"type": "text", "text": "  history  "},
                {"type": "text", "text": "tail"}
            ]
        }]
    });
    for (source, expected_text, expected_marks) in [
        // Gemma-4 accumulation pattern: dict.get('text') | default('') concatenated onto a namespace string.
        (
            "{% set ns = namespace(s='') %}{% for part in messages[0].content %}{% set ns.s = ns.s + (part.get('text') | default('')) %}{% endfor %}{{ ns.s }}",
            "  history  tail",
            vec![Mark::Hint("  history  ".len())],
        ),
        (
            "{{ (messages[0].content[0].get('text', '') | trim) ~ messages[0].content[1].get('text', '') }}",
            "historytail",
            vec![Mark::Hint("history".len())],
        ),
        (
            "{{ messages[0].content[0].get('text', '') | replace('his', 'HIS') }}{{ messages[0].content[1].get('text', '') }}",
            "  HIStory  tail",
            vec![Mark::Hint("  HIStory  ".len())],
        ),
        (
            "{{ messages[0].content[0].get('missing', 'fallback') ~ messages[0].content[1].get('text', '') }}",
            "fallbacktail",
            vec![],
        ),
    ] {
        let rendered = CompiledTemplate::compile(source)
            .unwrap()
            .render(context.as_object().unwrap(), &[(0, 1)])
            .unwrap();
        assert_eq!(rendered.text, expected_text, "{source}");
        assert_eq!(rendered.marks, expected_marks, "{source}");
    }
    let string_parts = json!({"messages": [{"content": "  history  "}]});
    let from_values = CompiledTemplate::compile(
        "{{ (messages[0].values() | first | trim) ~ '!' }}",
    )
    .unwrap()
    .render(string_parts.as_object().unwrap(), &[(0, 1)])
    .unwrap();
    assert_eq!(from_values.text, "history!");
    assert_eq!(from_values.marks, vec![Mark::Hint("history".len())]);
}

#[test]
fn recipe_defaults_are_controls_and_request_values_are_ordinary() {
    let context = json!({
        "bos_token": "<s>",
        "extras": ["<a>", {"key": "<b>"}],
        "overridden": "<c>",
        "messages": [{"content": "<d>"}],
    });
    let rendered = CompiledTemplate::compile(
        "{{ bos_token }}{{ extras[0] }}{% for key, text in extras[1].items() %}{{ text }}{% endfor %}\
         {{ overridden }}{{ messages[0].content }}",
    )
    .unwrap()
    .render_with_defaults(context.as_object().unwrap(), &[], &["bos_token", "extras"])
    .unwrap();
    assert_eq!(rendered.text, "<s><a><b><c><d>");
    assert_eq!(rendered.ordinary, [9..15]);
}

#[test]
fn qwen_content_macro_keeps_hints_only_when_its_result_is_emitted() {
    let context = json!({"messages":[{"role":"user","content":[
        {"type":"text","text":"  Earlier history.\n"},
        {"type":"text","text":"Newest action."}]}],
        "enable_thinking":false,"add_generation_prompt":true});
    let template = CompiledTemplate::compile(&crate::template_fixtures::template("qwen38", "chat_template")[..])
    .unwrap();
    let plain = template.render(context.as_object().unwrap(), &[]).unwrap();
    let marked = template
        .render(context.as_object().unwrap(), &[(0, 1)])
        .unwrap();
    assert_eq!(marked.text, plain.text);
    let hints: Vec<_> = marked
        .marks
        .into_iter()
        .filter(|mark| matches!(mark, Mark::Hint(_)))
        .collect();
    assert_eq!(hints, [Mark::Hint(plain.text.find("Newest action.").unwrap())]);
}

#[test]
fn huggingface_generation_annotations_preserve_text_and_message_marks() {
    let rendered = CompiledTemplate::compile("A{% generation %}{{ text }}{% endgeneration %}{% mark %}B")
        .unwrap().render(json!({"text":"café 世界"}).as_object().unwrap(), &[]).unwrap();
    assert_eq!(rendered.text, "Acafé 世界B");
    assert_eq!(rendered.marks, vec![super::Mark::Byte("Acafé 世界".len())]);
}

#[test]
fn boolean_identity_tests_accept_bare_and_parenthesized_arguments() {
    compare("{{ a is sameas false }} {{ b is not sameas false }} {{ a is sameas(false) }}",
        json!({"a":false,"b":true}));
}

#[test]
fn strftime_now_is_defined_and_uses_local_calendar_time() {
    let source = "{% if strftime_now is defined %}{{ strftime_now('%Y-%m-%d') }}{% endif %}";
    let rendered = CompiledTemplate::compile(source).unwrap().render(&serde_json::Map::new(), &[]).unwrap();
    assert_eq!(rendered.text.len(), 10);
    assert_eq!(&rendered.text[4..5], "-");
    assert_eq!(&rendered.text[7..8], "-");
}

#[test]
fn literal_replacement_maps_hints_and_drops_cuts_inside_replaced_spans() {
    for (first, second, expected) in [("a", "bc", None), ("abc", "tail", Some(1)), ("café", "abc", Some(5))] {
        let context=json!({"messages":[{"content":[{"type":"text","text":first},{"type":"text","text":second}]}]});
        let template=CompiledTemplate::compile("{% set body %}{{ messages[0].content[0].text }}{{ messages[0].content[1].text }}{% endset %}{{ body|replace('abc','X') }}").unwrap();
        let rendered=template.render(context.as_object().unwrap(), &[(0,1)]).unwrap();
        assert_eq!(rendered.text,format!("{first}{second}").replace("abc","X"));
        assert_eq!(rendered.marks,expected.map(super::Mark::Hint).into_iter().collect::<Vec<_>>());
    }
}

#[test]
fn json_object_members_preserves_literals_order_and_duplicate_keys() {
    let source = r#" {"z":1e2,"a":[1,  2],"z":-0,"obj":{ "b" : false },"s":"café\n\u4e16","nil":null} "#;
    let template = CompiledTemplate::compile("{{ json_object_members(source) | tojson(ensure_ascii=false) }}").unwrap();
    let context = json!({"source": source});
    let rendered = template.render(context.as_object().unwrap(), &[]).unwrap();
    let members: Json = serde_json::from_str(&rendered.text).unwrap();
    assert_eq!(members, json!([
        ["z",100.0,"1e2"], ["a",[1,2],"[1,  2]"], ["z",-0.0,"-0"],
        ["obj",{"b":false},"{ \"b\" : false }"], ["s","café\n世",r#""café\n\u4e16""#], ["nil",null,"null"]
    ]));
    for source in ["[]", "null", "1", "{", "{\"x\":1} trailing", "{\"x\":}"] {
        let context = json!({"source":source});
        assert!(template.render(context.as_object().unwrap(), &[]).is_err(), "{source}");
    }
    assert!(CompiledTemplate::compile("{{ json_object_members([]) }}").unwrap().render(&Map::new(), &[]).is_err());
}

/// Every occurrence of `marker` in the rendered text must lie in request text.
fn assert_ordinary(rendered: &RenderedTemplate, marker: &str, label: impl std::fmt::Display) {
    for (start, _) in rendered.text.match_indices(marker) {
        assert!(
            rendered.ordinary.iter().any(|r| start < r.end && start + marker.len() > r.start),
            "{label}, byte={start}: {:?}",
            &rendered.text[start.saturating_sub(30)..start + marker.len()]
        );
    }
}

#[test]
fn request_keys_and_builtin_results_keep_provenance() {
    let marker = "<|image|>";
    let context = json!({"key":marker,"object":{marker:"x"},"text":"{\"<|image|>\": {\"<|image|>\": \"x\"}}"});
    for expression in [
        "(object|items)[0][0]",
        "(object|dictsort)[0][0]",
        "object.keys()[0]",
        "object.items()[0][0]",
        "(text|fromjson|items)[0][0]",
        "((text|fromjson)[key]|items)[0][0]",
        "{object: 1}",
        "{object: 1}|tojson",
        "({object: 1}|items|first)[0]",
        "{[key]: 1}",
        "{key: none}|items",
        "{key: none}|list",
        "{key: none}|tojson",
        "namespace(object)",
        "[key, '<|image|>']|trim",
        "[key, '<|image|>']|string",
        "json_object_members(text)",
    ] {
        let rendered = CompiledTemplate::compile(&format!("{{{{ {expression} }}}}"))
            .unwrap()
            .render(context.as_object().unwrap(), &[])
            .unwrap();
        assert!(rendered.text.contains(marker), "{expression}");
        assert_ordinary(&rendered, marker, expression);
    }
}

#[test]
fn sliced_request_text_coalesces_ordinary_ranges() {
    let context = json!({"body":"x".repeat(1000)});
    let rendered = CompiledTemplate::compile("{{ body[:0] }}{{ body[1:] }}")
        .unwrap().render(context.as_object().unwrap(), &[]).unwrap();
    assert_eq!(rendered.ordinary, vec![0..999]);
}

/// Runs filters, methods and builtin functions over operands that mix template text
/// (`<control>`) with request text (`<|image|>`). The first run takes the request text from the
/// context; the second spells the same bytes as a template literal.
///
/// An exact builtin returns its operands' own characters: request characters stay ordinary and
/// template characters do not. Any other builtin marks its whole result ordinary. With
/// template text alone, nothing is ordinary in either case.
#[test]
fn builtins_keep_provenance_over_mixed_operands() {
    let context = json!({"r": "<|image|>"});
    // Each expression names its operands `{m}` (a string), `{l}` (a list) and `{d}` (a mapping),
    // which mix `<control>` text with the request text `{r}`.
    let expand = |expression: &str, request: &str| {
        expression
            .replace("{m}", "('<control>' + {r} + '</control>')")
            .replace("{l}", "['<control>', {r}, '</control>']")
            .replace("{d}", "{'<control>': {r}}")
            .replace("{r}", request)
    };
    let render = |expression: &str, request: &str| {
        CompiledTemplate::compile(&format!("{{{{ {} }}}}", expand(expression, request)))
            .unwrap_or_else(|error| panic!("{expression}: {error}"))
            .render(context.as_object().unwrap(), &[])
            .unwrap_or_else(|error| panic!("{expression}: {error}"))
    };
    let overlaps = |rendered: &RenderedTemplate, at: usize, length: usize| {
        rendered.ordinary.iter().any(|r| at < r.end && at + length > r.start)
    };
    // (expression, whether the result still holds the template's `<control>`)
    let exact = [
        ("{m}|safe", true),
        ("{m}|trim", true),
        ("{m}|string", true),
        ("{m}|default('unused')", true),
        ("{m}|d('unused')", true),
        ("{l}|join", true),
        ("{l}|join(',')", true),
        ("{l}|list|join", true),
        ("{l}|sort|join", true),
        ("{l}|unique|join", true),
        ("([{r}, '<control>']|last) + ([{r}, '<control>']|first)", true),
        ("{d}|items|first|join", true),
        ("{d}|dictsort|first|join", true),
        ("({m}).strip()", true),
        ("({m}).lstrip()", true),
        ("({m}).rstrip()", true),
        ("({m}).split('!')|join", true),
        ("({m}).rsplit('!', 1)|join", true),
        ("({m}).split('<control>')|join", false),
        ("({d}).get('<control>')", false),
        ("(({d}).keys()|first) + (({d}).values()|first)", true),
        ("({d}).items()|first|join", true),
        ("dict(a={m}).a", true),
        ("namespace(a={m}).a", true),
    ];
    for (expression, control) in exact {
        let rendered = render(expression, "r");
        assert!(rendered.text.contains("<|image|>"), "{expression}: {rendered:?}");
        assert_eq!(rendered.text.contains("<control>"), control, "{expression}: {rendered:?}");
        for (at, _) in rendered.text.match_indices("<control>") {
            assert!(!overlaps(&rendered, at, "<control>".len()), "{expression}: {rendered:?}");
        }
        for (at, _) in rendered.text.match_indices("<|image|>") {
            assert!(overlaps(&rendered, at, "<|image|>".len()), "{expression}: {rendered:?}");
        }
        let literal = render(expression, "'<|image|>'");
        assert_eq!(literal.text, rendered.text, "{expression}");
        assert!(literal.ordinary.is_empty(), "{expression}: {literal:?}");
    }
    let whole = [
        "{m}|upper",
        "{m}|lower",
        "{m}|capitalize",
        "{m}|replace('x', 'y')",
        "({m}).upper()",
        "({m}).lower()",
        "({m}).capitalize()",
        "({m}).replace('x', 'y')",
        "{l}|string",
        "{l}|tojson",
        "{m}|tojson",
        "{d}|tojson",
        "('\"' + {r} + '\"')|fromjson",
        "json_object_members('{\"k\": \"' + {r} + '\"}')|first|join",
    ];
    for expression in whole {
        let rendered = render(expression, "r");
        let mut covered = vec![false; rendered.text.len()];
        for range in &rendered.ordinary {
            covered[range.clone()].fill(true);
        }
        assert!(!covered.is_empty() && covered.iter().all(|byte| *byte), "{expression}: {rendered:?}");
        let literal = render(expression, "'<|image|>'");
        assert_eq!(literal.text, rendered.text, "{expression}");
        assert!(literal.ordinary.is_empty(), "{expression}: {literal:?}");
    }
}

#[test]
fn exact_string_operations_preserve_template_controls() {
    let context = json!({"body":"  é<|image|>  "});
    for expression in [
        "['<control>', body|trim, '</control>']|join",
        "['<control>', body|trim, '<control>', '</control>']|unique|join",
        "['<control>', body|trim, '</control>']|sort|join",
        "('<control>' + body + '</control>').strip()",
        "('<control>' + body + '</control>').split('!')[0]",
        "('<control>' + body + '</control>')[:]",
        "dict(body=body, control='<control>').get('control') + body",
    ] {
        let rendered = CompiledTemplate::compile(&format!("{{{{ {expression} }}}}"))
            .unwrap()
            .render(context.as_object().unwrap(), &[])
            .unwrap();
        let marker = rendered.text.find("<|image|>").unwrap();
        assert!(
            rendered.ordinary.iter().any(|r| r.contains(&marker)),
            "{expression}"
        );
        assert!(
            !rendered
                .ordinary
                .iter()
                .any(|r| r.start < "<control>".len()),
            "{expression}: {rendered:?}"
        );
    }
}

#[test]
fn prepared_templates_mark_request_strings_and_object_keys_ordinary() {
    let marker = "<|image|>";
    fn mutations(value: &Json, marker: &str) -> Vec<Json> {
        let mut cases = Vec::new();
        match value {
            Json::String(_) => cases.push(json!(marker)),
            Json::Array(values) => {
                for (index, value) in values.iter().enumerate() {
                    for replacement in mutations(value, marker) {
                        let mut copy = values.clone();
                        copy[index] = replacement;
                        cases.push(Json::Array(copy));
                    }
                }
            }
            Json::Object(values) => {
                for (key, value) in values {
                    let mut copy = values.clone();
                    copy.remove(key);
                    copy.insert(marker.into(), value.clone());
                    cases.push(Json::Object(copy));
                    for replacement in mutations(value, marker) {
                        let mut copy = values.clone();
                        copy.insert(key.clone(), replacement);
                        cases.push(Json::Object(copy));
                    }
                }
            }
            _ => {}
        }
        cases
    }
    for (recipe, name, _) in PREPARED_TEMPLATES {
        let compiled =
            CompiledTemplate::compile(&crate::template_fixtures::template(recipe, name)).unwrap();
        for serialized in [false, true] {
            if serialized && !matches!(recipe, "step5" | "mimo_v2") {
                continue;
            }
            let context = prepared_context(marker, serialized);
            // Mutate structural fields too: invalid requests may fail template validation.
            for mutated in mutations(&context, marker) {
                if let Ok(rendered) = compiled.render(mutated.as_object().unwrap(), &[]) {
                    assert_ordinary(&rendered, marker, format!("{recipe}/{name}, context={mutated}"));
                }
            }
            let rendered = compiled.render(context.as_object().unwrap(), &[]).unwrap();
            assert_ordinary(&rendered, marker, format!("{recipe}/{name}, serialized={serialized}"));
            let count = rendered.text.matches(marker).count();
            assert!(count >= 5, "{recipe}/{name}: only {count} markers emitted");
        }
    }
}

/// Request text that spells no control leaves every control the template writes outside the
/// ordinary ranges, so an ordinary request tokenizes as it does without provenance. A builtin that
/// mixes template controls with request text and marks the whole result ordinary fails here.
#[test]
fn prepared_templates_keep_their_own_controls_for_ordinary_requests() {
    for (recipe, name, controls) in PREPARED_TEMPLATES {
        let compiled =
            CompiledTemplate::compile(&crate::template_fixtures::template(recipe, name)).unwrap();
        for serialized in [false, true] {
            if serialized && !matches!(recipe, "step5" | "mimo_v2") {
                continue;
            }
            let context = prepared_context("plain", serialized);
            let rendered = compiled.render(context.as_object().unwrap(), &[]).unwrap();
            assert!(!rendered.ordinary.is_empty(), "{recipe}/{name}: no request text recorded");
            let mut written = 0;
            for control in controls {
                for (at, _) in rendered.text.match_indices(control) {
                    written += 1;
                    assert!(
                        !crate::frontend::overlaps_ordinary(&rendered.ordinary, at, at + control.len()),
                        "{recipe}/{name}: {control} at {at} is ordinary in {rendered:?}"
                    );
                }
            }
            assert!(written >= 4, "{recipe}/{name}: only {written} controls written");
        }
    }
}

/// Prepared templates, with the control spellings each one writes for the roles, reasoning and
/// tool calls of `prepared_context` (the markers of the recipe contracts, and the other added
/// tokens the template emits).
const PREPARED_TEMPLATES: [(&str, &str, &[&str]); 9] = [
    ("glm53", "chat_template", &["<|system|>", "<|user|>", "<|assistant|>", "<|observation|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]),
    ("qwen38", "chat_template", &["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]),
    ("step5", "chat_template", &["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]),
    ("mimo_v2", "chat_template", &["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]),
    ("mimo_v2", "chat_template.flash-rl", &["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]),
    ("minimax_m3", "chat_template", &["]~b]", "]~!b[", "[e~[", "<mm:think>", "</mm:think>", "<tool_call>", "</tool_call>"]),
    ("nemotron_h", "chat_template", &["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]),
    ("gemma4", "chat_template.google", &["<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>"]),
    ("gemma4", "chat_template.google-e2b-e4b", &["<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>"]),
];

/// A conversation, tools and documents in which every request string is `marker`.
fn prepared_context(marker: &str, serialized: bool) -> Json {
    let tools = json!([{"type":"function","function":{"name":marker,"description":marker,
        "parameters":{"type":"object","properties":{marker:{"type":"string","description":marker,"enum":[marker]}},"required":[marker]}}}]);
    let mut arguments = json!({marker:marker,"nested":{marker:null}});
    if serialized {
        arguments = Json::String(arguments.to_string());
    }
    json!({"messages":[
        {"role":"system","content":marker},
        {"role":"user","content":marker},
        {"role":"assistant","content":marker,"reasoning_content":marker,"tool_calls":[
            {"id":marker,"type":"function","function":{"name":marker,"arguments":arguments}}]},
        {"role":"tool","tool_call_id":marker,"name":marker,"content":marker},
        {"role":"user","content":[{"type":"text","text":marker}]}],
        "tools":tools,"documents":[{"title":marker,"text":marker}],
        "bos_token":"<s>","eos_token":"</s>","add_generation_prompt":true,"preserve_thinking":true})
}

#[test]
fn string_format_supports_positional_keyword_escapes_and_provenance() {
    let context = json!({"tag": ":opensource", "user": "alice", "n": 42});
    for (source, expected) in [
        ("{{ '<think{}>'.format(tag) }}", "<think:opensource>"),
        ("{{ '{1}-{0}'.format('a', 'b') }}", "b-a"),
        ("{{ '{name}:{count}'.format(name=user, count=n) }}", "alice:42"),
        ("{{ '{{literal}} {}'.format(tag) }}", "{literal} :opensource"),
        ("{{ '{} {}'.format('x', 'y') }}", "x y"),
    ] {
        let compiled = CompiledTemplate::compile(source).unwrap();
        let rendered = compiled.render(context.as_object().unwrap(), &[]).unwrap();
        assert_eq!(rendered.text, expected, "{source}");
    }
    for bad in [
        "{{ '{} {}'.format('only_one') }}",
        "{{ '{0} {}'.format('a', 'b') }}",
        "{{ '{} {0}'.format('a', 'b') }}",
        "{{ '{missing}'.format(x=1) }}",
        "{{ '{unclosed'.format(1) }}",
        "{{ 'stray}'.format() }}",
        "{{ '{:d}'.format(1) }}",
        "{{ '{!r}'.format('x') }}",
        "{{ '{+0}'.format('x') }}",
        "{{ '{a.b}'.format(a={'b': 1}) }}",
        "{{ '{0[0]}'.format(['x']) }}",
    ] {
        let compiled = CompiledTemplate::compile(bad).unwrap();
        assert!(compiled.render(context.as_object().unwrap(), &[]).is_err(), "{bad}");
    }
    // Template literal parts remain non-ordinary while request-supplied arguments stay ordinary.
    let compiled = CompiledTemplate::compile(
        "{%- set HYTK = ':opensource' -%}{{ '<think{}>'.format(HYTK) }}{{ '[{}]'.format(user) }}",
    )
    .unwrap();
    let rendered = compiled.render(context.as_object().unwrap(), &[]).unwrap();
    assert_eq!(rendered.text, "<think:opensource>[alice]");
    let think_end = "<think:opensource>".len();
    assert!(!crate::frontend::overlaps_ordinary(&rendered.ordinary, 0, think_end));
    let alice_start = rendered.text.find("alice").unwrap();
    assert!(crate::frontend::within_ordinary(&rendered.ordinary, alice_start, alice_start + 5));
    assert!(!crate::frontend::overlaps_ordinary(&rendered.ordinary, think_end, think_end + 1));

    // Receiver formatting drops receiver checkpoint hints (matching split/strip), while whole
    // substituted message arguments keep their checkpoint hints (matching concatenation).
    let hinted_ctx = json!({"messages":[{"content":"a{}b"}]});
    let receiver_formatted = CompiledTemplate::compile("{{ messages[0].content.format('x') }}")
        .unwrap()
        .render(hinted_ctx.as_object().unwrap(), &[(0, 1)])
        .unwrap();
    assert_eq!(receiver_formatted.text, "axb");
    assert_eq!(
        receiver_formatted.marks.iter().filter(|m| matches!(m, Mark::Hint(_))).count(),
        0
    );
    let arg_formatted = CompiledTemplate::compile("{{ '<u:{}>'.format(messages[0].content) }}")
        .unwrap()
        .render(hinted_ctx.as_object().unwrap(), &[(0, 1)])
        .unwrap();
    assert_eq!(arg_formatted.text, "<u:a{}b>");
    assert_eq!(
        arg_formatted.marks.iter().filter(|m| matches!(m, Mark::Hint(_))).count(),
        1
    );
}

#[test]
fn map_filter_and_sequence_count_index_methods() {
    let ctx = json!({
        "items": [
            {"id": "c1", "nested": {"k": "v1"}},
            {},
            {"id": null, "nested": {"k": "v2"}},
            {"id": 0},
            {"id": false}
        ],
        "nums": [10, 20, 10, 30, 20],
        "words": ["Alpha", "BETA", "gAmMa"],
        "text": "αβγαβ",
        "pairs": [["a", "b"], ["c", "d"]]
    });

    // map(attribute=..., default=...) replaces only Undefined, preserving None/0/false.
    let compiled = CompiledTemplate::compile(
        "{{ items | map(attribute='id', default='DEF') | list | tojson }}",
    )
    .unwrap();
    assert_eq!(
        compiled.render(ctx.as_object().unwrap(), &[]).unwrap().text,
        r#"["c1", "DEF", null, 0, false]"#
    );

    // Dotted attribute path & integer attribute index.
    let dotted = CompiledTemplate::compile(
        "{{ items | map(attribute='nested.k', default='-') | list | tojson }}|{{ pairs | map(attribute=1) | list | tojson }}",
    )
    .unwrap();
    assert_eq!(
        dotted.render(ctx.as_object().unwrap(), &[]).unwrap().text,
        r#"["v1", "-", "v2", "-", "-"]|["b", "d"]"#
    );

    // Filter-name forwarding in map().
    let filtered = CompiledTemplate::compile(
        "{{ words | map('lower') | list | tojson }}|{{ ['a', 'b'] | map('replace', 'a', 'z') | list | tojson }}",
    )
    .unwrap();
    assert_eq!(
        filtered.render(ctx.as_object().unwrap(), &[]).unwrap().text,
        r#"["alpha", "beta", "gamma"]|["z", "b"]"#
    );

    // list.count, list.index with optional start/stop and negative bounds.
    let seq = CompiledTemplate::compile(
        "{{ nums.count(10) }},{{ nums.count(99) }},{{ nums.index(20) }},{{ nums.index(20, 2) }},{{ nums.index(10, -4, -1) }}",
    )
    .unwrap();
    assert_eq!(
        seq.render(ctx.as_object().unwrap(), &[]).unwrap().text,
        "2,0,1,4,2"
    );

    // str.count and str.index on multi-byte Unicode strings (char indices, not bytes).
    let str_ops = CompiledTemplate::compile(
        "{{ text.count('αβ') }},{{ text.count('αβ', 1) }},{{ text.count('') }},{{ text.index('γ') }},{{ text.index('α', 1) }}",
    )
    .unwrap();
    assert_eq!(
        str_ops.render(ctx.as_object().unwrap(), &[]).unwrap().text,
        "2,1,6,2,3"
    );

    // Provenance: map(attribute=...) preserves request ordinary ranges while keeping template default non-ordinary.
    let prov = CompiledTemplate::compile(
        "{%- for x in items | map(attribute='id', default='<ctrl>') | list -%}[{{ x }}]{%- endfor -%}",
    )
    .unwrap();
    let rendered = prov.render(ctx.as_object().unwrap(), &[]).unwrap();
    assert_eq!(rendered.text, "[c1][<ctrl>][None][0][False]");
    let c1_start = rendered.text.find("c1").unwrap();
    assert!(crate::frontend::within_ordinary(&rendered.ordinary, c1_start, c1_start + 2));
    let ctrl_start = rendered.text.find("<ctrl>").unwrap();
    assert!(!crate::frontend::overlaps_ordinary(
        &rendered.ordinary,
        ctrl_start,
        ctrl_start + "<ctrl>".len()
    ));

    // Error cases fail cleanly without panicking.
    for bad in [
        "{{ items | map }}",
        "{{ items | map('lower', attribute='id') }}",
        "{{ items | map(attribute='id', unknown=1) }}",
        "{{ items | map(attribute='') }}",
        "{{ nums.count() }}",
        "{{ nums.index(999) }}",
        "{{ nums.index(10, 3) }}",
        "{{ text.index('missing') }}",
    ] {
        let compiled = CompiledTemplate::compile(bad).unwrap();
        assert!(
            compiled.render(ctx.as_object().unwrap(), &[]).is_err(),
            "{bad}"
        );
    }
}

#[test]
fn ling33_bailing_v3_chat_template_full_rendering() {
    // Exact inclusionAI/Ling-3.3-flash chat_template.jinja.
    const TEMPLATE: &str = r##"{#- Bailing V3 unified chat template -#}
{#- Supports: multimodal content, enable_thinking, preserved thinking, tool calling, add_vision_id -#}

{#- ==================== thinking normalization ==================== -#}
{%- if enable_thinking is not defined %}
    {%- set enable_thinking = true %}
{%- endif %}
{%- if enable_thinking %}
    {%- set thinking_instruction = 'detailed thinking on' %}
{%- else %}
    {%- set thinking_instruction = 'detailed thinking off' %}
{%- endif %}

{#- ==================== preserved thinking normalization ==================== -#}
{%- if preserve_thinking is not defined %}
    {%- set preserve_thinking = true %}
{%- endif %}

{#- ==================== vision / video counters ==================== -#}
{%- set image_count = namespace(value=0) %}
{%- set video_count = namespace(value=0) %}

{#- ==================== render_content macro ==================== -#}
{%- macro render_content(content, do_vision_count, is_system_content=false) %}
    {%- if content is string %}
        {{- content }}
    {%- elif content is iterable and content is not mapping %}
        {%- for item in content %}
            {%- set item_type = item.type if item.type is defined else '' %}
            {%- if item_type == 'image' or (not item_type and ('image' in item or 'image_url' in item)) %}
                {%- if do_vision_count %}
                    {%- set image_count.value = image_count.value + 1 %}
                {%- endif %}
                {%- if add_vision_id is defined and add_vision_id %}
                    {{- 'Picture ' ~ image_count.value ~ ': ' }}
                {%- endif %}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' }}
            {%- elif item_type == 'video' or (not item_type and 'video' in item) %}
                {%- if do_vision_count %}
                    {%- set video_count.value = video_count.value + 1 %}
                {%- endif %}
                {%- if add_vision_id is defined and add_vision_id %}
                    {{- 'Video ' ~ video_count.value ~ ': ' }}
                {%- endif %}
                {{- '<|video_start|><|video_pad|><|video_end|>' }}
            {%- elif item_type == 'text' or (not item_type and 'text' in item) %}
                {{- item.text }}
            {%- else %}
                {{- raise_exception('Unexpected item type in content list: each item must have type image/video/text.') }}
            {%- endif %}
        {%- endfor %}
    {%- elif content is none or content is undefined %}
        {{- '' }}
    {%- else %}
        {{- raise_exception('Unexpected content type: expected string, list, or none.') }}
    {%- endif %}
{%- endmacro %}

{#- ==================== messages guard ==================== -#}
{%- if not messages %}
    {{- raise_exception('No messages provided.') }}
{%- endif %}

{#- ==================== system message ==================== -#}
{{- '<role>SYSTEM</role>' }}
{%- set has_thinking_instruction = false %}
{%- if messages[0].role == 'system' %}
    {%- set system_content = render_content(messages[0].content, false, true) %}
    {%- if 'detailed thinking on' in system_content or 'detailed thinking off' in system_content %}
        {%- set has_thinking_instruction = true %}
    {%- endif %}
    {{- system_content }}
    {%- if (tools or not has_thinking_instruction) and system_content and system_content[-1] != '\n' %}
        {{- '\n' }}
    {%- endif %}
{%- endif %}
{%- if tools %}
    {{- "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>\n\nIf none of the functions can be used, point it out. If the given question lacks the parameters required by the function, also point it out.\nIf you need to use a function, for each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}</arg_value>\n<arg_key>{arg-key-2}</arg_key>\n<arg_value>{arg-value-2}</arg_value>\n...\n</tool_call>\n" }}
{%- endif %}
{%- if not has_thinking_instruction %}
    {{- thinking_instruction }}
{%- endif %}
{{- '<|role_end|>' }}

{#- ==================== multi_step_tool: find last real user query ==================== -#}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" %}
        {%- set user_content = render_content(message.content, false) %}
        {%- if not(user_content.startswith('<tool_response>') and user_content.endswith('</tool_response>')) %}
            {%- set ns.multi_step_tool = false %}
            {%- set ns.last_query_index = index %}
        {%- endif %}
    {%- endif %}
{%- endfor %}

{#- ==================== message loop ==================== -#}
{%- set tool_batch = namespace(start=0, contents=[]) %}
{%- for message in messages %}
    {%- if message.role == "user" %}
        {%- set content = render_content(message.content, true) %}
        {{- '<role>HUMAN</role>' + content + '<|role_end|>' }}
    {%- elif message.role == "system" %}
        {%- if not loop.first %}
            {%- set content = render_content(message.content, true, true) %}
            {{- '<role>SYSTEM</role>' + content + '<|role_end|>' }}
        {%- endif %}
    {%- elif message.role == "assistant" %}
        {%- set content = render_content(message.content, true) %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string and message.reasoning_content != '' %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- else %}
            {%- if '</think>' in content %}
                {%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}
                {%- set content = content.split('</think>')[-1].lstrip('\n') %}
            {%- endif %}
        {%- endif %}
        {%- set content = content.rstrip('\n') if message.tool_calls else content %}
        {%- if preserve_thinking or loop.index0 > ns.last_query_index %}
            {%- if reasoning_content != '' %}
                {{- '<role>ASSISTANT</role>' + '\n<think>' + reasoning_content.strip('\n') + '</think>' + content.lstrip('\n') }}
            {%- else %}
                {{- '<role>ASSISTANT</role>\n<think></think>' + content }}
            {%- endif %}
        {%- else %}
            {{- '<role>ASSISTANT</role>\n<think></think>' + content }}
        {%- endif %}
        {%- if message.tool_calls %}
            {%- for tool_call in message.tool_calls %}
                {%- if (loop.first and content) or (not loop.first) %}
                    {{- '\n' }}
                {%- endif %}
                {%- set tc = tool_call %}
                {%- if tool_call.function %}
                    {%- set tc = tool_call.function %}
                {%- endif %}
                {{- '<tool_call>' + tc.name }}
                {%- set _args = tc.arguments %}
                {%- for k, v in _args.items() %}
                    {{- '\n<arg_key>' + k + '</arg_key>' }}
                    {{- '\n<arg_value>' }}
                    {%- if v is string %}
                        {{- v }}
                    {%- else %}
                        {{- v | tojson(ensure_ascii=False) }}
                    {%- endif %}
                    {{- '</arg_value>' }}
                {%- endfor %}
                {{- '\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|role_end|>' }}
    {%- elif message.role == "tool" %}
        {%- if loop.first or (messages[loop.index0 - 1].role != "tool") %}
            {%- set tool_batch.start = loop.index0 %}
            {%- set tool_batch.contents = [] %}
            {{- '<role>OBSERVATION</role>' }}
        {%- endif %}
        {%- set content = render_content(message.content, true) %}
        {%- set tool_batch.contents = tool_batch.contents + [content] %}
        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}
            {%- set responses = tool_batch.contents %}
            {%- set previous = messages[tool_batch.start - 1] if tool_batch.start > 0 else none %}
            {%- if responses|length > 1 and previous and previous.role == "assistant" and previous.tool_calls %}
                {%- set call_ids = previous.tool_calls | map(attribute='id', default='') | list %}
                {%- set result_ids = messages[tool_batch.start:loop.index] | map(attribute='tool_call_id', default='') | list %}
                {%- if call_ids|length == result_ids|length and call_ids != result_ids %}
                    {#- Positional responses require a complete one-to-one match to the immediately preceding calls. -#}
                    {%- set ordered = namespace(contents=[], valid=true) %}
                    {%- for call_id in call_ids %}
                        {%- if (call_id is not integer and (call_id is not string or not call_id))
                            or call_ids.count(call_id) != 1 or result_ids.count(call_id) != 1 %}
                            {%- set ordered.valid = false %}
                        {%- else %}
                            {%- set result_index = result_ids.index(call_id) %}
                            {%- set result_id = result_ids[result_index] %}
                            {%- set response = responses[result_index] %}
                            {#- Keep media placeholders aligned with payloads collected before rendering. -#}
                            {%- if (result_id is not string and result_id is not integer)
                                or '<|image_pad|>' in response or '<|video_pad|>' in response %}
                                {%- set ordered.valid = false %}
                            {%- endif %}
                            {%- set ordered.contents = ordered.contents + [response] %}
                        {%- endif %}
                    {%- endfor %}
                    {%- if ordered.valid %}
                        {%- set responses = ordered.contents %}
                    {%- endif %}
                {%- endif %}
            {%- endif %}
            {%- for response in responses %}
                {{- '\n<tool_response>\n' }}
                {{- response }}
                {{- '\n</tool_response>' }}
            {%- endfor %}
            {{- '<|role_end|>' }}
        {%- endif %}
    {%- else %}
        {%- set content = render_content(message.content, true) %}
        {{- '<role>' + message.role + '</role>' + content + '<|role_end|>' }}
    {%- endif %}
{%- endfor %}

{#- ==================== generation prompt ==================== -#}
{%- if add_generation_prompt %}
    {{- '<role>ASSISTANT</role>' }}
    {%- if enable_thinking %}
        {{- '\n<think>' }}
    {%- else %}
        {{- '\n<think></think>' }}
    {%- endif %}
{%- endif %}"##;

    let compiled = CompiledTemplate::compile(TEMPLATE).unwrap();

    // 1. Basic think on
    let r = compiled
        .render(
            json!({"messages": [{"role": "user", "content": "Hello"}], "add_generation_prompt": true})
                .as_object()
                .unwrap(),
            &[],
        )
        .unwrap();
    assert_eq!(
        r.text,
        "<role>SYSTEM</role>detailed thinking on<|role_end|><role>HUMAN</role>Hello<|role_end|><role>ASSISTANT</role>\n<think>"
    );

    // 2. System message + enable_thinking=false
    let r = compiled
        .render(
            json!({
                "messages": [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "Hello"}
                ],
                "enable_thinking": false,
                "add_generation_prompt": true
            })
            .as_object()
            .unwrap(),
            &[],
        )
        .unwrap();
    assert_eq!(
        r.text,
        "<role>SYSTEM</role>You are helpful.\ndetailed thinking off<|role_end|><role>HUMAN</role>Hello<|role_end|><role>ASSISTANT</role>\n<think></think>"
    );

    // 3. Explicit thinking instruction in system message avoids duplicate line
    let r = compiled
        .render(
            json!({
                "messages": [
                    {"role": "system", "content": "Be concise.\ndetailed thinking off"},
                    {"role": "user", "content": "Hi"}
                ],
                "enable_thinking": true,
                "add_generation_prompt": true
            })
            .as_object()
            .unwrap(),
            &[],
        )
        .unwrap();
    assert_eq!(
        r.text,
        "<role>SYSTEM</role>Be concise.\ndetailed thinking off<|role_end|><role>HUMAN</role>Hi<|role_end|><role>ASSISTANT</role>\n<think>"
    );

    // 4. preserve_thinking=false drops earlier turn reasoning while keeping post-last-query reasoning
    let r = compiled
        .render(
            json!({
                "messages": [
                    {"role": "user", "content": "Q1"},
                    {"role": "assistant", "reasoning_content": "old thought", "content": "A1"},
                    {"role": "user", "content": "Q2"},
                    {"role": "assistant", "content": "<think>\nrecent thought\n</think>\nA2"}
                ],
                "preserve_thinking": false,
                "add_generation_prompt": true
            })
            .as_object()
            .unwrap(),
            &[],
        )
        .unwrap();
    assert_eq!(
        r.text,
        "<role>SYSTEM</role>detailed thinking on<|role_end|><role>HUMAN</role>Q1<|role_end|><role>ASSISTANT</role>\n<think></think>A1<|role_end|><role>HUMAN</role>Q2<|role_end|><role>ASSISTANT</role>\n<think>recent thought</think>A2<|role_end|><role>ASSISTANT</role>\n<think>"
    );

    // 5. Tools + assistant tool calls (Unicode ensure_ascii=False) + multi-tool tool_call_id reordering
    let r = compiled
        .render(
            json!({
                "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}],
                "messages": [
                    {"role": "system", "content": "Use tools."},
                    {"role": "user", "content": "Weather in Sydney and Tokyo?"},
                    {
                        "role": "assistant",
                        "reasoning_content": "Need both cities.",
                        "content": "",
                        "tool_calls": [
                            {"id": "call_1", "function": {"name": "get_weather", "arguments": {"city": "Sydney", "meta": {"unit": "°C"}}}},
                            {"id": "call_2", "function": {"name": "get_weather", "arguments": {"city": "Tokyo", "days": 3}}}
                        ]
                    },
                    {"role": "tool", "tool_call_id": "call_2", "content": "Tokyo: 18C"},
                    {"role": "tool", "tool_call_id": "call_1", "content": "Sydney: 24C"}
                ],
                "add_generation_prompt": true
            })
            .as_object()
            .unwrap(),
            &[],
        )
        .unwrap();
    assert_eq!(
        r.text,
        "<role>SYSTEM</role>Use tools.\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}}}}\n</tools>\n\nIf none of the functions can be used, point it out. If the given question lacks the parameters required by the function, also point it out.\nIf you need to use a function, for each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}</arg_value>\n<arg_key>{arg-key-2}</arg_key>\n<arg_value>{arg-value-2}</arg_value>\n...\n</tool_call>\ndetailed thinking on<|role_end|><role>HUMAN</role>Weather in Sydney and Tokyo?<|role_end|><role>ASSISTANT</role>\n<think>Need both cities.</think><tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Sydney</arg_value>\n<arg_key>meta</arg_key>\n<arg_value>{\"unit\": \"°C\"}</arg_value>\n</tool_call>\n<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Tokyo</arg_value>\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n</tool_call><|role_end|><role>OBSERVATION</role>\n<tool_response>\nSydney: 24C\n</tool_response>\n<tool_response>\nTokyo: 18C\n</tool_response><|role_end|><role>ASSISTANT</role>\n<think>"
    );

    // 6. Tool response containing <|image_pad|> preserves original positional order
    let r = compiled
        .render(
            json!({
                "messages": [
                    {"role": "user", "content": "Inspect"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "c1", "function": {"name": "f", "arguments": {}}},
                            {"id": "c2", "function": {"name": "g", "arguments": {}}}
                        ]
                    },
                    {"role": "tool", "tool_call_id": "c2", "content": [{"type": "image"}, {"type": "text", "text": "img2"}]},
                    {"role": "tool", "tool_call_id": "c1", "content": "txt1"}
                ],
                "add_generation_prompt": true
            })
            .as_object()
            .unwrap(),
            &[],
        )
        .unwrap();
    assert_eq!(
        r.text,
        "<role>SYSTEM</role>detailed thinking on<|role_end|><role>HUMAN</role>Inspect<|role_end|><role>ASSISTANT</role>\n<think></think><tool_call>f\n</tool_call>\n<tool_call>g\n</tool_call><|role_end|><role>OBSERVATION</role>\n<tool_response>\n<|vision_start|><|image_pad|><|vision_end|>img2\n</tool_response>\n<tool_response>\ntxt1\n</tool_response><|role_end|><role>ASSISTANT</role>\n<think>"
    );

    // 7. Multimodal image items + add_vision_id + ordinary provenance check
    let r = compiled
        .render(
            json!({
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "Compare with "},
                        {"image_url": "ignored"},
                        {"type": "text", "text": " carefully."}
                    ]
                }],
                "add_vision_id": true,
                "add_generation_prompt": true
            })
            .as_object()
            .unwrap(),
            &[],
        )
        .unwrap();
    assert_eq!(
        r.text,
        "<role>SYSTEM</role>detailed thinking on<|role_end|><role>HUMAN</role>Picture 1: <|vision_start|><|image_pad|><|vision_end|>Compare with Picture 2: <|vision_start|><|image_pad|><|vision_end|> carefully.<|role_end|><role>ASSISTANT</role>\n<think>"
    );
    let vision_tag = "<|vision_start|><|image_pad|><|vision_end|>";
    let first_tag = r.text.find(vision_tag).unwrap();
    assert!(!crate::frontend::overlaps_ordinary(
        &r.ordinary,
        first_tag,
        first_tag + vision_tag.len()
    ));
    let compare_at = r.text.find("Compare with ").unwrap();
    assert!(crate::frontend::within_ordinary(
        &r.ordinary,
        compare_at,
        compare_at + "Compare with ".len()
    ));

    // 8. User text spoofing <|image_pad|> stays inside ordinary ranges
    let spoof = compiled
        .render(
            json!({
                "messages": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "literal <|image_pad|>"}]}],
                "add_generation_prompt": true
            })
            .as_object()
            .unwrap(),
            &[],
        )
        .unwrap();
    let real_pad = spoof.text.find("<|image_pad|>").unwrap();
    let literal_pad = spoof.text.rfind("<|image_pad|>").unwrap();
    assert!(literal_pad > real_pad);
    assert!(!crate::frontend::overlaps_ordinary(
        &spoof.ordinary,
        real_pad,
        real_pad + "<|image_pad|>".len()
    ));
    assert!(crate::frontend::within_ordinary(
        &spoof.ordinary,
        literal_pad,
        literal_pad + "<|image_pad|>".len()
    ));

    // 9. Empty messages triggers raise_exception
    let err = compiled
        .render(json!({"messages": []}).as_object().unwrap(), &[])
        .unwrap_err();
    assert!(err.message.contains("No messages provided."), "{err}");
}
