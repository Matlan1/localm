# SPDX-License-Identifier: AGPL-3.0-or-later
"""What declares and what calls something, for each tree-sitter grammar.

``@name`` is the declared name inside the declaration ``@t``, ``@f`` the called
expression; :func:`..uses.last_name` takes the name out of both."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Queries:
    """The queries of one grammar: *definitions* of functions, classes and the like,
    *values* (constants, fields, members of an enum), *calls*, and *owners*: what a
    definition belongs to where no definition around it says so. *also* names ways another
    file may spell a name declared here (``uses.other_spellings``). *listed* is what only an outline
    names besides the definitions. *traits*: ``headed`` a function has a head and a body,
    ``announces`` a file holds only heads, ``selves`` a member is declared behind a name for its object (``this.total``),
    ``modules`` a file is reached by its import, ``sourced`` a file is taken in by running it, so what an edit left behind is not said, ``one_space`` a name stands for one thing in a namespace, ``bare`` a member
    needs no ``this``. *gives*: a pattern for how a file gives the name ``@`` where the grammar shows no declaration."""
    definitions: str
    values: str
    calls: str
    owners: str = ""
    also: tuple[str, ...] = ()
    listed: str = ""
    traits: str = ""
    gives: str = ""


def _named(*nodes: str) -> str:
    """The query for *nodes* that hold their name in the field ``name``."""
    return "[" + "".join(f"({node} name:(_) @name)" for node in nodes) + "] @t\n"


_FS_NAMES = "(value_declaration_left [(identifier_pattern)(typed_pattern)(repeat_pattern)(paren_pattern)] @name)"
_FS = """
(type_definition (_ (type_name type_name:(_) @name)) @t)
(module_defn (identifier) @name) @t (exception_definition exception_name:(_) @name) @t
(member_defn (member_signature (identifier) @name)) @t
([(named_module name:(long_identifier (identifier) @name .)) (namespace name:(long_identifier (identifier) @name .))]) @t
"""
_FS_VALUES = "[(record_field . (identifier) @name) (union_type_case (identifier) @name) (enum_type_case (identifier) @name)] @t"
_FS_GIVES = r"\blet\s+(?:(?:rec|inline|mutable|private|internal|public)\s+)*\(?(?:\w+\s*,\s*)*@\s*,|\bval\s+(?:mutable\s+)?@\b"


_C_FUNCTION = "[(function_declarator)(_ (function_declarator))(_ (_ (function_declarator)))] @name"
_C = r"""
(function_definition declarator:(_) @name) @t
((ERROR (function_declarator declarator:(_) @name)) @t (#not-match? @name "^[A-Z0-9_]+$"))
(struct_specifier name:(_) @name body:(_)) @t
(union_specifier name:(_) @name body:(_)) @t
(enum_specifier name:(_) @name body:(_)) @t
(type_definition declarator:(_) @name) @t
(preproc_function_def name:(_) @name) @t
"""
_C_VALUES = """
(preproc_def name:(_) @name) @t
(enumerator name:(_) @name) @t
(field_declaration declarator:(_) @name) @t
(translation_unit (declaration declarator:[(identifier)(init_declarator)(array_declarator)] @name) @t)
"""

_JS_FUNCTION = "[(arrow_function)(function_expression)(generator_function)(class)]"
_JS = _named("function_declaration", "generator_function_declaration", "class_declaration",
             "method_definition") + f"""
(variable_declarator name:(identifier) @name value:{_JS_FUNCTION}) @t
(function_expression name:(_) @name) @t
((assignment_expression left:[(identifier)(member_expression)] @name right:{_JS_FUNCTION}) @t
  (#not-match? @name "^(module[.])?exports$"))
(variable_declarator name:(identifier) @name value:(call_expression function:(_) @f arguments:(arguments . {_JS_FUNCTION}))
  (#match? @f "(^|[.])(forwardRef|memo|useCallback)$")) @t
(pair key:[(property_identifier)(identifier)] @name
  value:[(arrow_function)(function_expression)(generator_function)]) @t
"""
_JS_LISTED = """(export_statement (class "class" @name !name) @t)
((assignment_expression left:(_) @l "=" @name right:[(function_expression !name)(generator_function !name)(arrow_function)]) @t
  (#match? @l "^(module[.])?exports$"))
((assignment_expression left:(_) @l right:[(class "class" @name !name) (class name:(_) @name)] @t) (#match? @l "^(module[.])?exports$"))"""
_JS_VALUES = """
(program (lexical_declaration (variable_declarator name:(identifier) @name) @t))
(program (variable_declaration (variable_declarator name:(identifier) @name) @t))
(program (export_statement (lexical_declaration (variable_declarator name:(identifier) @name) @t)))
"""
_JS_FIELDS = "(field_definition property:(_) @name) @t"
_TS_FIELDS = """
(public_field_definition name:(_) @name) @t (property_signature name:(_) @name) @t
(enum_body (property_identifier) @name @t) (enum_assignment name:(_) @name) @t
"""
_JS_CALLS = "(call_expression function:(_) @f) (new_expression constructor:(_) @f)"
_TS = _JS + _named(
    "interface_declaration", "type_alias_declaration", "enum_declaration", "abstract_class_declaration",
    "function_signature", "internal_module", "module", "abstract_method_signature", "method_signature") + """
(public_field_definition name:(_) @name value:[(arrow_function)(function_expression)]) @t
"""

_HEAD_GIVES = r"\b(?:class|record|struct)\s+\w++[^{;(]{0,200}\([^)]{0,2000}@(?<!\w@)\s*[,):=]"
_JS_GIVES = (r"\b(?:const|let|var)\s*[\[{](?:(?!\b(?:const|let|var)\s*[\[{])[^=]){0,500}\b@\b[^=]{0,500}[\]}]\s*=|\bas\s+@\b|\b(?:exports|prototype)\.@\s*=(?!=)"
            r"|\bmodule\.exports\s*=\s*\{[^}]{0,2000}@(?<!\w@)\s*[:,}]")
_TS_GIVES = _JS_GIVES + r"|\b(?:public|private|protected|readonly)\s+@\??\s*[:,)=]"

QUERIES = {
    "bash": Queries(_named("function_definition"), """
(program (variable_assignment name:(variable_name) @name) @t)
(program (declaration_command (variable_assignment name:(variable_name) @name) @t))
""", "(command name:(command_name (word) @f))", traits="sourced"),
    "c": Queries(_C + f"(declaration declarator:{_C_FUNCTION}) @t", _C_VALUES, "(call_expression function:(_) @f)", traits="headed one_space bare"),
    "cpp": Queries(_C + f"""
(declaration type:(_) declarator:{_C_FUNCTION}) @t
((declaration !type declarator:(function_declarator declarator:(_) @name)) @t (#not-match? @name "^[A-Z0-9_]+$"))
(declaration declarator:(operator_cast) @name) @t
(class_specifier name:(_) @name body:(_)) @t
(namespace_definition name:(_) @name) @t
(alias_declaration name:(_) @name) @t
(concept_definition name:(_) @name) @t
(field_declaration declarator:{_C_FUNCTION}) @t
""", _C_VALUES, """
(call_expression function:(_) @f) (new_expression type:(_) @f) (compound_literal_expression type:(_) @f)
""", traits="headed one_space bare"),
    "csharp": Queries(_named(
        "class_declaration", "struct_declaration", "interface_declaration", "enum_declaration",
        "record_declaration", "delegate_declaration", "method_declaration", "constructor_declaration",
        "property_declaration", "local_function_statement", "destructor_declaration") + """
(operator_declaration operator:_ @name) @t
(indexer_declaration "this" @name) @t
""", """
(field_declaration (variable_declaration (variable_declarator name:(_) @name))) @t
(event_field_declaration (variable_declaration (variable_declarator name:(_) @name))) @t
(enum_member_declaration name:(_) @name) @t
""", "(invocation_expression function:(_) @f) (object_creation_expression type:(_) @f)", also=("attribute",), traits="one_space bare", gives=_HEAD_GIVES),
    "fsharp": Queries(_FS + "".join(
        f"({node} (declaration_expression (function_or_value_defn {_FS_NAMES}) @t))\n"
        for node in ("file", "named_module", "module_defn", "namespace")) + """
(function_or_value_defn (function_declaration_left . "inline"? . (access_modifier)? .
  [(identifier)(op_identifier)(active_pattern)] @name)) @t
(member_defn (method_or_prop_defn name:(_) @name)) @t (member_defn (property_or_ident) @name) @t
(member_defn (additional_constr_defn "new" @name)) @t
(extern_binding (identifier) @name) @t
""", _FS_VALUES, """
(application_expression . (_) @f)
(infix_expression (infix_op) @o . (_) @f (#any-of? @o "|>" "||>" "|||>" ">>" "<|"))
(infix_expression . (_) @f . (infix_op) @o (#any-of? @o "<|" ">>"))
(class_inherits_decl . (_) @f) (object_expression (_) @f)
""", traits="one_space bare selves", gives=_FS_GIVES),
    "fsharp_signature": Queries(_FS + f"(value_definition {_FS_NAMES}) @t", _FS_VALUES, "", traits="headed announces one_space bare", gives=_FS_GIVES),
    "go": Queries(_named(
        "function_declaration", "method_declaration", "type_spec", "type_alias", "method_elem"), """
(source_file (const_declaration (const_spec name:(identifier) @name) @t))
(source_file (var_declaration [(var_spec name:(identifier) @name) @t
  (var_spec_list (var_spec name:(identifier) @name) @t)]))
(field_declaration name:(_) @name) @t
""", """
(call_expression function:(_) @f)
(type_conversion_expression type:(generic_type type:(_) @f))
(composite_literal type:(_) @f)
""", "(method_declaration receiver:(parameter_list (parameter_declaration type:(_) @name))) @t", traits="one_space"),
    "java": Queries(_named(
        "class_declaration", "interface_declaration", "enum_declaration", "record_declaration",
        "annotation_type_declaration", "method_declaration", "constructor_declaration",
        "compact_constructor_declaration", "annotation_type_element_declaration"), """
(field_declaration declarator:(variable_declarator name:(_) @name)) @t
(enum_constant name:(_) @name) @t
""", "(method_invocation name:(_) @f) (object_creation_expression type:(_) @f)", also=("getter", "property"), traits="one_space bare", gives=_HEAD_GIVES),
    "javascript": Queries(_JS + """
(field_definition property:(_) @name value:[(arrow_function)(function_expression)]) @t
""", _JS_VALUES + _JS_FIELDS, _JS_CALLS, also=("tag",), listed=_JS_LISTED, traits="modules", gives=_JS_GIVES + r"|\bthis\.@\s*=(?!=)"),
    "kotlin": Queries(_named("class_declaration", "object_declaration", "function_declaration") + """
(type_alias . _* "typealias" . (_) @name) @t
(companion_object name:(_) @name) @t
(secondary_constructor "constructor" @name) @t
""", """
([(source_file (property_declaration (variable_declaration . (identifier) @name)) @t)
  (class_body (property_declaration (variable_declaration . (identifier) @name)) @t)])
(class_parameter ["val" "var"] . (identifier) @name) @t
(enum_entry . (identifier) @name) @t
""", """
(call_expression . (_) @f)
(constructor_invocation . (_) @f)
(infix_expression . (_) . (identifier) @f)
(binary_expression left:(binary_expression left:(_) @f operator:"<") operator:">"
  right:(parenthesized_expression))
""", also=("getter",), traits="one_space bare", gives=r"\b(?:val|var)\s+@\b|" + _HEAD_GIVES),
    "powershell": Queries("""
(function_statement (function_name) @name) @t
(class_statement . (simple_name) @name) @t
(enum_statement . (simple_name) @name) @t
(class_method_definition (simple_name) @name) @t
""", """
(class_property_definition (variable) @name) @t
(enum_member (simple_name) @name) @t
((program (statement_list (pipeline (assignment_expression (left_assignment_expression) @name) @t)))
  (#match? @name "^([^$=]*])?[$]([{][^}]*[}]|[A-Za-z0-9_:]+)$"))
""", """
(command (command_name) @f)
(command (command_name_expr (command_name) @f))
(command (command_name_expr (path_command_name (path_command_name_token) @f)))
(invokation_expression (member_name (simple_name) @f))
""", traits="sourced"),
    "php": Queries(_named(
        "class_declaration", "interface_declaration", "trait_declaration", "enum_declaration",
        "function_definition", "method_declaration"), """
(const_element . (name) @name) @t
(property_element name:(_) @name) @t
(enum_case name:(_) @name) @t
""", """
(function_call_expression function:(_) @f)
(member_call_expression name:(_) @f)
(nullsafe_member_call_expression name:(_) @f)
(scoped_call_expression name:(_) @f)
(object_creation_expression [(name)(qualified_name)] @f)
""", also=("property",), traits="one_space", gives=r"\b(?:public|private|protected|readonly)\b(?:(?!\b(?:public|private|protected|readonly)\b)[^;(){}])*\$@\b"),
    "python": Queries(_named("function_definition", "class_definition"), """
(module (expression_statement (assignment left:(identifier) @name) @t))
(class_definition body:(block (expression_statement (assignment left:(identifier) @name) @t)))
""", "(call function:(_) @f)", also=("private",), traits="modules", gives=r"\bself\.@\s*(?::(?:(?!\bself\.@\s*:)[^=\n])+)?=(?!=)|^\w+\.@\s*=(?!=)|^[ \t]*+(?>(?:[\w, ]*?,\s*)?@\s*(?=[,=]))(?:,[\w, ]*+)?=(?!=)"),
    "ruby": Queries(_named("class", "module", "method", "singleton_method", "alias") + """
(assignment left:(constant) @name right:(call method:(identifier) @m) (#eq? @m "new")) @t
(call method:(identifier) @m arguments:(argument_list (simple_symbol) @name)
  (#any-of? @m "attr_reader" "attr_writer" "attr_accessor")) @t
(call method:(identifier) @m arguments:(argument_list . (simple_symbol) @name)
  (#any-of? @m "define_method" "alias_method")) @t
""", "(assignment left:(constant) @name) @t", "(call method:(_) @f)", also=("file",), traits="bare", gives=r"\b(?:attr_\w+|alias\w*|delegate|def_delegators?|scope|define_method|has_\w+|belongs_to|field)\b[^\n]{0,300}?:?\b@\b|@@\s*\|?\|?=(?!=)"),
    "rust": Queries(_named(
        "function_item", "function_signature_item", "struct_item", "enum_item", "union_item", "trait_item",
        "type_item", "associated_type", "macro_definition") + """
(mod_item name:(_) @name body:(_)) @t
(token_tree "fn" . [(identifier)(metavariable)] @name) @t
""", _named("const_item", "static_item", "enum_variant", "field_declaration"), r"""
(call_expression function:(_) @f)
(macro_invocation macro:(_) @f)
(struct_expression name:(_) @f)
((token_tree (identifier) @f . (token_tree) @a) (#match? @a "^\\("))
(token_tree (identifier) @f . "::" . "<")
""", "(impl_item type:(_) @name) @t", listed="(mod_item name:(_) @name !body) @t (impl_item type:(_) @name) @t",
                      gives=r"\bpub\s+use\b[^;]{0,300}\b@\s*[,;}]"),
    "scala": Queries(_named(
        "class_definition", "object_definition", "trait_definition", "enum_definition", "type_definition",
        "function_definition", "function_declaration", "given_definition"), """
(template_body [(val_definition pattern:(identifier) @name)(var_definition pattern:(identifier) @name)
  (val_declaration name:(_) @name)(var_declaration name:(_) @name)] @t)
""", """
(call_expression function:(_) @f)
(instance_expression (_) @f . (arguments))
(extends_clause type:(_) @f arguments:(_))
(infix_expression operator:(_) @f)
""", also=("getter", "setter"), traits="one_space bare", gives=r"\b(?:val|var)\s+@\b|" + _HEAD_GIVES),
    "swift": Queries(_named("class_declaration", "protocol_declaration") + """
(function_declaration "func" . name:_ @name) @t
(protocol_function_declaration "func" . name:_ @name) @t
(typealias_declaration "typealias" . name:(_) @name) @t
(associatedtype_declaration "associatedtype" . name:(_) @name) @t
(init_declaration "init" @name) @t
(deinit_declaration "deinit" @name) @t
(subscript_declaration "subscript" @name) @t
""", """
(class_body (property_declaration name:(_) @name) @t)
(enum_class_body (property_declaration name:(_) @name) @t)
(source_file (property_declaration name:(_) @name) @t)
(protocol_property_declaration name:(_) @name) @t
(enum_entry name:(_) @name) @t
""", """
(call_expression . (_) @f)
(constructor_expression constructed_type:(_) @f)
(comparison_expression lhs:(_) @f op:"<" rhs:(comparison_expression op:">" rhs:(tuple_expression)))
""", traits="one_space bare"),
    "tsx": Queries(_TS, _JS_VALUES + _TS_FIELDS, _JS_CALLS + """
(jsx_opening_element name:(_) @f) (jsx_self_closing_element name:(_) @f)
""", also=("tag",), listed=_JS_LISTED, traits="modules", gives=_TS_GIVES),
    "typescript": Queries(_TS, _JS_VALUES + _TS_FIELDS, _JS_CALLS, also=("tag",), listed=_JS_LISTED, traits="modules", gives=_TS_GIVES),
}
