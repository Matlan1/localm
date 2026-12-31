# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which tests of a file that looks through a folder of the checkout judge what they find there.

scripts/affected_tests.py selects a test file for a change in the folder it looks through.
JUDGES names, for a file whose other tests only try the check on samples of their own, the
tests whose result can change with the folder. When nothing but the folder selects the
file, those run and the others do not. A changed file the test file also spells by its name
(but one of affected_tests._READ_BY, whose names are common samples), or that ALSO_READS gives
it, runs the whole test file. A file without an entry runs every test that can reach the
checkout (tests/_tree_walks.py reading_tests).

tests/test_tree_scanners_registered.py holds the names to the test files, and refuses a
test that walks the checkout itself and is not named. Every test runs in the night.
"""

from __future__ import annotations

JUDGES: dict[str, tuple[str, ...]] = {
    "tests/plugins/coder/test_child_environment.py": (
        "test_every_start_says_which_environment_it_passes",
    ),
    "tests/plugins/coder/test_language_table.py": (
        "test_no_second_list_of_languages",
        "test_the_table_imports_nothing_that_reads_it",
    ),
    "tests/plugins/coder/test_no_hardcoded_call_examples.py": (
        "test_the_coder_writes_no_call_example_of_its_own",
    ),
    "tests/plugins/coder/test_run_nothing.py": (
        "test_every_place_that_starts_a_process_is_known",
    ),
    "tests/plugins/coder/test_step_table.py": (
        "test_every_reason_has_a_text",
        "test_every_tool_has_a_line_in_the_table",
        "test_the_table_reads_only_arguments_the_tools_have",
    ),
    "tests/plugins/coder/test_test_tool_table.py": (
        "test_no_second_list_of_test_tools",
    ),
    "tests/test_amd_windows_torch_pin_one_source.py": (
        "test_every_amd_windows_torch_pin_matches_hwdetect",
    ),
    "tests/test_bugreport_network_off.py": (
        "test_no_source_words_an_off_refusal_of_its_own",
    ),
    "tests/test_bump_koboldcpp_pin.py": (
        "test_the_pin_is_found_in_pins_py_by_the_scan",
        "test_the_real_tree_names_the_pin_only_in_pins_py",
    ),
    "tests/test_bump_sdcpp_pin.py": (
        "test_no_tracked_file_other_than_pins_names_the_pinned_release",
    ),
    "tests/test_bump_uv_pin.py": (
        "test_no_file_outside_the_five_pins_uv_from_a_release_download",
        "test_the_updaters_uv_download_reads_its_pin_from_the_setup_scripts",
    ),
    "tests/test_check_llama_abi.py": (
        "TestBoundFunctionsAreExportedByTheRuntime::test_every_required_llama_function_is_exported",
        "TestBoundFunctionsAreExportedByTheRuntime::test_every_required_mtmd_function_is_exported",
        "test_every_native_name_called_through_the_api_module_is_checked_or_a_python_helper",
        "test_localm_binds_none_of_the_functions_upstream_pruned",
        "test_localm_calls_none_of_the_b12470_deprecations_unconditionally",
        "test_the_real_bindings_fail_against_a_header_missing_one",
        "test_the_scan_finds_the_bindings_localm_makes",
    ),
    "tests/test_check_pins.py": (
        "test_every_file_that_pins_a_version_is_read_by_the_registry_or_explained",
        "test_the_not_a_version_list_has_no_stale_entries",
    ),
    "tests/test_ci_runner_files.py": (
        "TestSingleSink::test_every_publishing_script_imports_the_helper",
        "TestSingleSink::test_no_script_reads_a_runner_file_variable_except_the_helper",
    ),
    "tests/test_config_reads_off_the_loop.py": (
        "test_no_async_function_makes_folders_or_writes_the_store_on_the_loop",
    ),
    "tests/test_config_write.py": (
        "test_no_plugin_module_writes_global_config_directly",
    ),
    "tests/test_crash_watchdog_coder_jobs.py": (
        "test_every_server_localm_serves_goes_through_run_server",
    ),
    "tests/test_ctrlc_clean_stop.py": (
        "TestEveryWorkerAppliesTheGuard::test_no_other_worker_takes_the_watchdog_without_the_guard",
    ),
    "tests/test_debug_content_in_reports.py": (
        "test_every_log_call_behind_the_content_gate_uses_the_content_logger",
    ),
    "tests/test_debug_scrub.py": (
        "test_no_module_that_enables_debug_clears_localm_debug_with_delenv",
    ),
    "tests/test_discover.py": (
        "test_no_production_caller_passes_a_short_gpu_probe_deadline",
    ),
    "tests/test_docs_pages.py": (
        "test_every_link_and_heading_exists",
        "test_every_option_of_every_command_is_documented",
        "test_every_page_the_program_names_exists",
        "test_no_paragraph_is_a_wall_of_text",
    ),
    "tests/test_docs_reaudit_enumerations.py": (
        "test_architecture_md_route_modules_match_the_routes_package",
        "test_llamacpp_binding_module_table_lists_every_module_in_the_package",
        "test_ollama_api_auth_table_names_only_mounted_paths_and_every_constant_path",
    ),
    "tests/test_doctor_exit_and_findings.py": (
        "test_every_fault_switch_is_listed",
    ),
    "tests/test_embedding_model_writers_refuse_a_chat_model.py": (
        "test_every_writer_of_embedding_model_calls_the_one_refusal",
    ),
    "tests/test_event_loop_offload.py": (
        "test_the_real_tree_passes_the_gate",
    ),
    "tests/test_export_openapi.py": (
        "test_every_doc_page_is_in_the_nav_or_excluded",
        "test_nav_lists_only_files_that_exist",
    ),
    "tests/test_fault_trace_threads.py": (
        "test_every_faulthandler_enable_takes_all_threads_from_the_helper",
        "test_no_localm_code_arms_a_dump_that_runs_without_the_gil",
    ),
    "tests/test_gui.py": (
        "TestStaticFiles::test_index_served",
        "TestStaticFiles::test_pwa_shell_served",
    ),
    "tests/test_gui_esm_integrity.py": (
        "test_every_named_import_resolves_to_a_real_export",
        "test_no_unguarded_json_parse_of_localstorage",
    ),
    "tests/test_gui_js_route_contract.py": (
        "test_every_gui_fetch_hits_a_declared_route",
        "test_known_live_routes_are_seen_by_the_scanner",
        "test_matcher_rejects_an_undeclared_path",
    ),
    "tests/test_gui_link_colours.py": (
        "test_no_rule_gives_a_link_another_colour",
    ),
    "tests/test_gui_no_native_dialogs.py": (
        "test_no_native_browser_dialog_in_gui_javascript",
    ),
    "tests/test_host_weight_pinning.py": (
        "test_only_the_layout_and_the_opt_in_path_name_no_host",
    ),
    "tests/test_install_manifest.py": (
        "test_data_entries_cover_every_data_dir_child",
    ),
    "tests/test_media_backend_capabilities.py": (
        "test_no_comparison_of_the_backend_setting_with_a_string_literal_is_added",
        "test_only_the_backend_modules_reach_the_comfyui_generators",
        "test_the_backend_name_comparison_baseline_only_goes_down",
    ),
    "tests/test_merge_policy.py": (
        "test_every_pattern_names_something_that_exists_in_the_tree",
    ),
    "tests/test_model_name_gate.py": (
        "test_trust_remote_code_literal_is_gone_from_the_tree",
    ),
    "tests/test_mtp_arch_allowlist.py": (
        "test_the_real_tree_passes_the_gate",
    ),
    "tests/test_native_stderr_redirect_scope.py": (
        "test_fd2_redirect_is_entered_only_from_worker_process_code",
        "test_redirecting_classes_are_constructed_only_in_worker_processes",
    ),
    "tests/test_no_bare_secret_chmod.py": (
        "test_every_bare_chmod_0600_is_a_reviewed_site",
    ),
    "tests/test_no_console_window.py": (
        "TestWindowOpenersSentinel::test_no_test_file_opens_a_window_the_guard_cannot_see",
    ),
    "tests/test_no_gitignored_path_leak.py": (
        "test_no_tracked_python_file_leaks_a_gitignored_path_in_a_runtime_string",
    ),
    "tests/test_no_unguarded_json_parse.py": (
        "test_no_json_parse_in_the_package_is_unguarded_against_deep_nesting",
    ),
    "tests/test_no_untracked_authorization_header_writes.py": (
        "test_every_authorization_header_write_is_a_reviewed_site",
    ),
    "tests/test_old_second_card.py": (
        "test_every_caller_that_loads_a_gguf_model_asks_for_the_memory_of_its_cards",
        "test_every_llama_cpp_plan_takes_the_settings_without_the_old_card",
    ),
    "tests/test_one_server_switch_path.py": (
        "test_every_module_that_attaches_to_a_running_server_is_classified",
        "test_no_other_module_asks_a_server_to_load_a_model",
        "test_only_the_shared_path_probes_and_switches",
        "test_the_old_refusal_texts_are_gone",
    ),
    "tests/test_process_start_sites.py": (
        "test_every_start_site_is_recorded_or_named_and_starts_one_program",
        "test_the_long_lived_programs_go_through_start",
    ),
    "tests/test_process_tree_guard.py": (
        "test_only_install_manifest_reads_a_parent_pid",
    ),
    "tests/test_real_gguf_gate.py": (
        "test_no_test_file_wraps_a_runtime_or_model_load_in_a_broad_skip",
    ),
    "tests/test_routes_tell_no_owner_words.py": (
        "test_a_smaller_key_is_told_no_word_of_the_owners",
        "test_every_row_of_the_table_names_a_route",
        "test_the_owner_is_told_every_marked_word",
    ),
    "tests/test_selfcmd.py": (
        "test_no_shipped_file_starts_a_python_that_reads_its_folder",
    ),
    "tests/test_server_texts_name_no_switch.py": (
        "test_no_new_server_text_names_a_switch",
    ),
    "tests/test_settings_page.py": (
        "test_every_environment_variable_on_the_page_is_read_by_the_code",
    ),
    "tests/test_settings_place_names.py": (
        "test_every_settings_place_named_in_a_text_exists",
        "test_the_check_reads_every_kind_of_text",
    ),
    "tests/test_static_cache.py": (
        "test_assets_revalidate",
    ),
    "tests/test_store_lock_create_refused.py": (
        "test_every_lock_file_create_decides_access_denied_through_storekit",
    ),
    "tests/test_sysprog.py": (
        "test_no_system_program_is_launched_by_bare_name_anywhere_in_localm",
    ),
    "tests/test_tk_root.py": (
        "test_every_module_that_builds_tk_windows_collects_its_garbage",
        "test_no_test_skips_on_a_caught_tcl_error",
    ),
    "tests/test_tree_scanners_registered.py": (
        "test_a_test_that_walks_the_checkout_itself_is_named_a_judge",
        "test_every_file_a_judge_also_reads_is_one_its_scan_selects",
        "test_every_judging_test_exists_in_a_scanner",
        "test_the_registry_matches_the_walks_of_the_checkout",
    ),
    "tests/test_update_launchers.py": (
        "test_executables_match_the_tracked_file_modes",
    ),
    "tests/test_update_old_code_is_gone.py": (
        "test_the_old_swap_is_gone_from_localm",
    ),
    "tests/test_watch_route.py": (
        "test_every_event_stream_is_followed_or_waits_for_a_place",
    ),
}

#: Files a test file of JUDGES reads through a script or a module, without naming them.
ALSO_READS: dict[str, tuple[str, ...]] = {
    "tests/test_check_llama_abi.py": ("localm/setup_llama/pins.py",),
    "tests/test_check_pins.py": (
        "localm/inference/embedder.py", "localm/model_manager/registry.py", "localm/voice.py",
        "localm/media/koboldcpp/models.py", "localm/media/koboldcpp/pins.py", "localm/media/sdcpp/pins.py",
        "localm/setup_llama/pins.py"),
    "tests/test_routes_tell_no_owner_words.py": (
        "localm/media/native_workflows.py", "localm/media_workflows.py", "localm/plugins/gui/routes/jobs.py"),
}
