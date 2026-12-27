# Threats and their tests

A short list of what could go wrong when DevResolve reads text that it did not write, and the test that covers it. Each test is named as `module.test`. The tests are in `tests/`. The tools for labels and for private cases stay private, and so do their threats and tests.

**What is protected:** the computer of the person who runs a check, the text of a visitor, private labels and cases, and the trust in an answer. **What is not trusted:** submitted reports, scanned projects, pull requests, release notes, documentation, and everything that a model writes.

## Someone sends hostile code

| Threat | What prevents it | Test |
| --- | --- | --- |
| A scanned project runs code on the computer | Source is parsed as text. Nothing is imported, installed or run | `test_checker.test_scanned_code_never_runs` |
| A snippet sent to the MCP server runs code | The same reader, in a temporary folder | `test_integration_mcp.test_hostile_snippets` |
| A pull request changes how the Action works | Files come from the Git objects, and Python starts outside the checkout | `test_integration_action.test_attributes_and_modules_of_the_project_have_no_effect` |
| A name in a pull request becomes a shell command | No expression stands in a shell block | `test_integration_action.test_no_expression_reaches_a_shell` |
| A link or a path leads out of the project | Links are not followed, and paths are checked | `test_checker.test_links_are_not_followed`, `test_integration_action.test_a_tree_made_by_hand_cannot_leave_the_folder` |
| A file makes the checker hang | Limits for files, bytes, depth and names | `test_checker.test_deep_code_is_bounded`, `test_checker.test_many_calls_in_one_long_line_finish` |
| A public project attacks the computer of the study | One commit is fetched without hooks, stored logins or submodules, read as text and deleted. One source file of each project with a finding was kept as text for the reading | `test_prevalence.test_git_fetches_one_commit_without_hooks_logins_or_submodules`, `test_prevalence.test_an_authored_project_is_fetched_checked_and_deleted` |
| Text from a file breaks a report | Text is escaped in every format | `test_cli.test_hostile_text` |

## Someone attacks the public service

| Threat | What prevents it | Test |
| --- | --- | --- |
| A huge request uses up memory | The body limit stops reading at 65,536 bytes | `test_api.test_transport_body_limit_with_and_without_length` |
| One visitor uses up the service | An allowance for each visitor, with a bounded table | `test_api.test_rate_limit_state_bound_and_concurrent_access` |
| Many networks fill that table to lock out others | A new client takes the place of the one that used least, with its count | `test_rate_limit.test_many_networks_do_not_lock_out_a_visitor` |
| Browsing the catalog blocks investigations | A second allowance | `test_catalog_api.test_the_catalog_has_its_own_allowance` |
| A hostile id or filter reaches a file | Entries are looked up in memory by a checked id | `test_catalog_api.test_unknown_and_hostile_ids` |
| The log or an error shows what a visitor typed | Fixed words only | `test_api.test_privacy_canary_and_provider_context`, `test_catalog_api.test_the_log_names_the_route_and_not_the_input` |
| The server runs scikit-learn or a check | Neither is in the running app | `test_catalog_api.test_the_running_app_never_imports_scikit_learn` |

## A text gives orders to a model

| Threat | What prevents it | Test |
| --- | --- | --- |
| A report tells the provider to change the answer | The policy decides. A proposal that differs is rejected | `test_investigation.test_invalid_proposals_rejected`, `test_investigation.test_conflicting_and_injected_evidence` |
| A release note tells the local model what to write | An answer can only fill fixed fields with words of the note | `test_local_model.test_a_model_that_obeys_a_hostile_note_changes_nothing` |
| A model names code, a path or a command to run | A model may only name values from a fixed list | `test_verifier.test_bad_requests`, `test_verifier_environments.test_worker_refuses_another_version` |
| A model asks a tool for more than it may | Only two tools exist. A program is one of a fixed list, every input is checked against its limits before a process starts, and a refused call counts | `test_agent.test_a_request_outside_the_limits_is_refused`, `test_agent.test_refused_calls_get_a_reason_and_count` |
| A passage of the documentation tells the agent what to do or to answer | Text is data. An answer needs its evidence, whatever a text says | `test_agent.test_an_instruction_in_a_passage_changes_nothing` |
| The agent invents a quote, or says "same" beside a run that differs | A check without a model compares the answer with what the tools returned, and marks it as not supported | `test_agent.test_a_false_quote_is_not_supported`, `test_agent.test_same_beside_a_difference_is_not_supported` |
| An agent goes on without an end | At most 4 requests, 6 tool calls and 3 comparisons for one question, and no new step after 120 seconds except the answer | `test_agent.test_four_requests_and_the_last_one_may_only_answer`, `test_agent.test_the_time_of_one_question` |
| The saved state of the agent was changed and runs code when it is read | Plain data only, without pickle and without foreign classes | `test_agent_graph.test_no_pickle_and_no_foreign_class` |
| A model claims a finding that is not there | Only a comparison of both versions counts | `test_local_model.test_a_claim_of_the_model_is_not_a_finding` |
| A model file holds code, or was changed | Fixed revision and hash, one safe file format | `test_local_model.test_every_file_is_pinned_and_no_file_holds_code`, `test_local_model.test_a_missing_or_changed_file_is_refused` |

## Private data leaves the computer

| Threat | What prevents it | Test |
| --- | --- | --- |
| A report shows a local path | Paths are relative or replaced | `test_cli.test_no_source_text_or_local_path_in_any_format` |
| A label, a case name or a private file is sent to the hosted model | A request holds both codes and both versions, or one public note, or two calls with their settings, our summary of the change and the verdicts of earlier tries | `test_hosted_study.test_only_both_codes_and_both_versions_are_sent`, `test_hosted_study.test_the_search_prompt_is_the_one_of_the_local_model_and_one_sentence` |
| The key of the hosted model ends in a file or a message | It goes into one header only | `test_hosted_study.test_the_key_is_in_one_header_and_in_nothing_that_is_written` |
| The study sends more requests than allowed | Each request is counted in a file before it is sent | `test_hosted_study.test_a_request_is_in_the_file_before_it_is_sent`, `test_hosted_study.test_the_limits_stop_before_a_request` |
| LangSmith gets a key, a local path or a signature of the model | It is off unless one command switches it on. A text with a path or a secret setting is left out as a whole, and signatures are never sent | `test_agent_graph.test_a_variable_cannot_switch_it_on`, `test_agent_graph.test_what_is_sent` |
| The name of a public project enters Git | Only totals are saved, and a text that looks like a name or an address is refused | `test_prevalence.test_the_results_refuse_names_and_addresses`, `test_prevalence.test_the_tracked_sample_belongs_to_the_rules_and_holds_no_name` |
| A setting switches on a paid provider | Keyless is the default, and a key alone changes nothing | `test_investigation.test_keyless_even_if_key_present` |

## An answer is wrong and looks right

| Threat | What prevents it | Test |
| --- | --- | --- |
| Another version is treated as a supported one | Exact versions only | `test_cli.test_unsupported_versions_are_never_mapped` |
| A changed call is called preserved | Only saved runs of the same edit count, and edits around the call are looked for | `test_repairs_hostile.test_the_second_set`, `test_repairs_hostile.test_the_third_set`, `test_repairs_hostile.test_the_fourth_set`, `test_repairs_project` |
| A changed settings or requirements file beside a correct edit goes unseen | The other files of both copies are compared by content. One that differs is named and gives exit code 3 | `test_repairs_files.test_a_changed_file_is_named`, `test_integration_action.test_another_changed_file_is_not_proved` |
| A saved run no longer fits the code | Hashes of the code, the data and the content | `test_verifier.test_run_then_check` |
| The test releases influence a choice | They are scored once, and only with a frozen choice. Drawing the lists and labelling read their texts without the tags | `test_changelog.test_test_part_is_refused_without_a_valid_choice` |

## What remains

- The checker reads code and does not run it. Aliases, factories and settings from another file are followed by their names only. Unchanged decorators, callers outside the project and saved objects are not followed. A settings file such as YAML is compared by content only: one that differs between two copies is named and gives exit code 3, but the answer about the call stays. Text files such as `.txt` are taken as documentation, apart from requirements and constraints files. At their first run, 41 of 61 hostile pairs of a second set, 23 of 40 of a third set and 83 of 97 projects of a fourth set got an answer that was not safe. Two are left, one in the second set and one in the fourth, so other cases that nobody has written yet are likely. [Limits of the catalog](CATALOG.md#limits-of-the-catalog).
- For `KMeans` and `k_means`, preserved means the same groups and not the same group numbers. With more groups than different rows, equal groups can get other numbers. The answer says so, and it is undecided when the project uses the numbers in a way that is not known to be harmless.
- A hostile sentence can still distract the small local model. It changed the accepted records for 3 of 5 authored notes. The product does not use this model, and the records are never run.
- The study of public code reads files of strangers. They are parsed and never run, but Git and the parser do read them, with the rights of the person who starts the study.
- The studies of a hosted model sent authored cases, summaries from our catalog, public release notes and passages of the public documentation to an online service. The questions, steps and answers of the agent also went to LangSmith. What these services keep is outside our control.
- The check of the agent proves where an answer comes from, not that it is right. A person can also approve an answer without support, and the kept file then says so.
- The visitor allowance trusts one header of the host and restarts with the process. Somebody with very many networks can still close the full table for new visitors until the window ends, but needs half an allowance for every place in it: 15,360 requests in one window with the default settings.
- The fixtures and the two scikit-learn environments run with the rights of the person who starts them. There is no sandbox. This is acceptable only because every fixture is part of this repository.
- The code, the rules and these tests come from the same project, and nobody outside it has checked them. No outside security review took place.
- The Action has not run on GitHub.
