# Main-study pre-commitment 2: generation experiments E3, E4 and X6 (Idea 86)

Written 2026-11-29T08:12:39Z at git commit `2dda7b9bcff158d5d47f73cb8923cd8afa770940`. Committed before any E3, E4 or X6 answer is generated and before any accuracy or flip analysis of main-study data. It freezes the code and settings of E3 (with E5b), E4 and X6 module by module (frozen_sha256: one SHA-256 per module and per configuration section; X4's modules and its configuration section are frozen separately by prereg_x4.md, decisions log: generation pre-commitment split) and records the result of the setup check of Mistral-7B-Instruct-v0.3, Gemma-2-9B-it and the two FP8 Llama models (200 non-study prompts twice; pass at least 196 identical; fallback as in the decisions log). The hypotheses, the H3 rule, the models, prompts and thresholds were frozen by the plan hash in pre-commitment 1. Any change after this point is logged in the decisions log and reported.

Pre-commitment 1 (prereg_main.md) is not re-written; its SHA-256 is recorded below. code_hash is the whole package at this commit. frozen_check records that the code and settings used by E1, E2, E5a and X5 are byte-identical to the commit pre-commitment 1 records; every step repeats this check and stops on an unlogged difference.

```json
{
 "meta": {
  "git_commit": "2dda7b9bcff158d5d47f73cb8923cd8afa770940",
  "unit_tests": {
   "code_hash": "469568cd0fab0568f414ad84b899df737e20c353d271f9634bedfa571b7c1b49",
   "git_commit": "2dda7b9bcff158d5d47f73cb8923cd8afa770940",
   "passed": true,
   "utc": "2026-11-29T08:09:40Z"
  },
  "written_utc": "2026-11-29T08:12:39Z"
 },
 "state": {
  "answer_models": {
   "M1": {
    "repo": "meta-llama/Llama-3.1-8B-Instruct",
    "revision": "0e9e39f249a16976918f6564b8830bc894c89659"
   },
   "M1F": {
    "repo": "RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8",
    "revision": "870a1177ed082c0ba5dbefd62573ab8f91803f6a"
   },
   "M2": {
    "repo": "Qwen/Qwen2.5-14B-Instruct",
    "revision": "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"
   },
   "M3": {
    "repo": "mistralai/Mistral-7B-Instruct-v0.3",
    "revision": "c170c708c41dac9275d15a8fff4eca08d52bab71"
   },
   "M4": {
    "repo": "google/gemma-2-9b-it",
    "revision": "11c9b309abf73637e4b6f9a3fa1e92e615547819"
   },
   "M5F": {
    "repo": "RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8",
    "revision": "f8d0de9953e442c2fd4da32a1d4da8afb8c9452e"
   }
  },
  "code_hash": "469568cd0fab0568f414ad84b899df737e20c353d271f9634bedfa571b7c1b49",
  "config_hash": "f6208ca302666b069a2a8093eecc25635e1c51a6cf10982341733e5aa58b79dc",
  "experiments": [
   "E3",
   "E5b",
   "E4",
   "X6"
  ],
  "frozen_check": {
   "config_sections": {
    "compress": {
     "sha256": "acbca6f3e6538ff35ad2b85fc3c404c5bf8946b2508bc42c30e06e2766c6b686",
     "status": "identical"
    },
    "data": {
     "sha256": "77075909164c49bf68fec659fcece0b8f3286b2cd0267e9f194f9c421a5ea594",
     "status": "identical"
    },
    "hypotheses": {
     "sha256": "6915aaafb4d14332c8756e555b52e99eea7c5132b53d8458a69a2e2e8312828e",
     "status": "identical"
    },
    "isolation": {
     "sha256": "208872a6933155a8d1507b1afb661d617e7172bbaaa967a9eb448c484b3dba29",
     "status": "identical"
    },
    "mechanism": {
     "sha256": "c08b6a6be82e02dcb90d77bce0421fababeace3c2d1068d40f0cdc8a8c08d462",
     "status": "identical"
    },
    "paths": {
     "sha256": "b9d00d688c877ec89486f3eb50253cefd4dd3999d972c2e7446f7be5ec410ca6",
     "status": "identical"
    },
    "render": {
     "sha256": "02689066dc24396b2f450086f1a8f3ae26bd96278c7a81a07670a54432afec63",
     "status": "identical"
    },
    "sample": {
     "sha256": "4106160ca80ff4f652a3c56854083722d597bd723a1cd9778ee60c18fc8626fb",
     "status": "identical"
    },
    "seed": {
     "sha256": "434c9b5ae514646bbd91b50032ca579efec8f22bf0b4aac12e65997c418e0dd6",
     "status": "identical"
    },
    "stats": {
     "sha256": "1d6172f61e76b7c41e4f9b1e01c42a0aef364a28203766a8b8c3feeedc48187f",
     "status": "identical"
    },
    "study": {
     "sha256": "e4a9e4d8baa71a9d8ebf56ec8ae3ea1e82be9f96ae6fe89e36d701d4a5337f30",
     "status": "identical"
    },
    "x5": {
     "sha256": "de44254db9672bdd218272ebf610c8f21ad8b620a98cb71736ecf3586abb3769",
     "status": "identical"
    }
   },
   "logged_changes": [],
   "modules": {
    "audit.py": {
     "sha256": "9ce35d1a1065cea05fe175944d6afae5567a86155efc42c1337f2c2bcb70935e",
     "status": "identical"
    },
    "compress.py": {
     "sha256": "2537049cede4e714c69eedf75e2e8ded32e1d8fab93985c18660079b89fb5eb3",
     "status": "identical"
    },
    "config.py": {
     "sha256": "4129fc8fb6fac88c9e628153cc5e5f048d9aae91d7f8f3cf1b6f02855a0e7b16",
     "status": "identical"
    },
    "data.py": {
     "sha256": "95f00831f021c1c4cbb7ae0b76b3a93c2b4349d8b939d176708ec40e55ad8c30",
     "status": "identical"
    },
    "isolation.py": {
     "sha256": "4cf955c1c9416ce000e2d09685c27a53034cfc335eddae0620fb922b5bd8444b",
     "status": "identical"
    },
    "lexicon.py": {
     "sha256": "976cd726e7d5d36636914b51f63565fca02a46bf60a939d28be9f3f3081eea27",
     "status": "identical"
    },
    "mechanism.py": {
     "sha256": "f178cfe8fd3902990e316ffecee0d34c323fecb9976512c69462f3b25248fe80",
     "status": "identical"
    },
    "metrics.py": {
     "sha256": "788e003322d809534d569ecbe48b97f5bd616bcadfc65e0ebe39ce3ec39f6c9d",
     "status": "identical"
    },
    "render.py": {
     "sha256": "54e2deeade4adb6d8a0596a7e4f203620f792c5a9dbc3a5d69138deb47c44d73",
     "status": "identical"
    },
    "score.py": {
     "sha256": "468a2d058463b500dc6c1873e4b7e6271157d6b382f09eaf5f54d0d6da34af18",
     "status": "identical"
    },
    "stats.py": {
     "sha256": "84a0f5fc72e123f9037622b4d13a0133268acfd257b87f7c4782fe7e3401c5b7",
     "status": "identical"
    },
    "study.py": {
     "sha256": "24287561036323b422dc251fac00faaf0b0b345b9b30620c38c2f160abb755bf",
     "status": "identical"
    },
    "summaries.py": {
     "sha256": "557f4295737e02444f1e82ed57bf2bda764f84fa56aa423ea393091438b0dd33",
     "status": "identical"
    },
    "survival.py": {
     "sha256": "782f6b292f80f5ebf0d02522a43f386b4b50210ede89cf79005cf554c9060b37",
     "status": "identical"
    },
    "x5.py": {
     "sha256": "45bd3f8c318b50f74a785d7febc028ad5ba1607c4c06f29f00588bd9e27f0ca7",
     "status": "identical"
    }
   },
   "not_frozen_config": [
    "plan_sources",
    "priorities"
   ],
   "not_frozen_modules": [
    "__init__.py",
    "__main__.py",
    "cli.py",
    "generate.py",
    "prereg.py"
   ],
   "prereg_main_code_hash": "566425b9515f746bc932e1ec539e84677798326107d0cd32929d69a8acb4100d",
   "prereg_main_commit": "d6db07b7c366b0cf728ac4b0075bd872768584a1",
   "prereg_main_config_hash": "bbb1260f96c9b35120e78d58a4cf18db5fd84df311a32d6b0a04fd9711570412",
   "prereg_main_sha256": "a40666cb4dc10046b2af48c80619448025d750d138ebf0f3efa9512e6ea1b04a"
  },
  "frozen_sha256": {
   "config:compress": "acbca6f3e6538ff35ad2b85fc3c404c5bf8946b2508bc42c30e06e2766c6b686",
   "config:data": "77075909164c49bf68fec659fcece0b8f3286b2cd0267e9f194f9c421a5ea594",
   "config:e4": "9db683df1ba31a6cdb0fec57b5a0284491e84475b7f5a62b2e85e0b3320d8d97",
   "config:generate": "7443dd7ad4d2e0dbb55c964fd52cca6006f6af894b5d7f7c3450e0b0d2b5260e",
   "config:hypotheses": "6915aaafb4d14332c8756e555b52e99eea7c5132b53d8458a69a2e2e8312828e",
   "config:isolation": "208872a6933155a8d1507b1afb661d617e7172bbaaa967a9eb448c484b3dba29",
   "config:mechanism": "c08b6a6be82e02dcb90d77bce0421fababeace3c2d1068d40f0cdc8a8c08d462",
   "config:paths": "b9d00d688c877ec89486f3eb50253cefd4dd3999d972c2e7446f7be5ec410ca6",
   "config:render": "02689066dc24396b2f450086f1a8f3ae26bd96278c7a81a07670a54432afec63",
   "config:sample": "4106160ca80ff4f652a3c56854083722d597bd723a1cd9778ee60c18fc8626fb",
   "config:seed": "434c9b5ae514646bbd91b50032ca579efec8f22bf0b4aac12e65997c418e0dd6",
   "config:setup_check": "cedb3fcfdc276de6e628674584cd670b19c8ce82e6be0296b889447c42c37890",
   "config:stats": "1d6172f61e76b7c41e4f9b1e01c42a0aef364a28203766a8b8c3feeedc48187f",
   "config:study": "e4a9e4d8baa71a9d8ebf56ec8ae3ea1e82be9f96ae6fe89e36d701d4a5337f30",
   "config:x5": "de44254db9672bdd218272ebf610c8f21ad8b620a98cb71736ecf3586abb3769",
   "config:x6": "44b7012c2bd96c851390ec9809f9e0abbb625c1ec2ed56f627dc2955dc1e8cb7",
   "module:audit.py": "9ce35d1a1065cea05fe175944d6afae5567a86155efc42c1337f2c2bcb70935e",
   "module:compress.py": "2537049cede4e714c69eedf75e2e8ded32e1d8fab93985c18660079b89fb5eb3",
   "module:config.py": "4129fc8fb6fac88c9e628153cc5e5f048d9aae91d7f8f3cf1b6f02855a0e7b16",
   "module:data.py": "95f00831f021c1c4cbb7ae0b76b3a93c2b4349d8b939d176708ec40e55ad8c30",
   "module:gen.py": "2b14eb03e6ca2806b9345b9c375763c89b2cd20bcc04b4f22987e42feca3b41b",
   "module:generate.py": "bbefcad732131cebbbca87a00f69f4bd231132b72f99acc40ffa5111bbfb865b",
   "module:isolation.py": "4cf955c1c9416ce000e2d09685c27a53034cfc335eddae0620fb922b5bd8444b",
   "module:lexicon.py": "976cd726e7d5d36636914b51f63565fca02a46bf60a939d28be9f3f3081eea27",
   "module:mechanism.py": "f178cfe8fd3902990e316ffecee0d34c323fecb9976512c69462f3b25248fe80",
   "module:metrics.py": "788e003322d809534d569ecbe48b97f5bd616bcadfc65e0ebe39ce3ec39f6c9d",
   "module:render.py": "54e2deeade4adb6d8a0596a7e4f203620f792c5a9dbc3a5d69138deb47c44d73",
   "module:score.py": "468a2d058463b500dc6c1873e4b7e6271157d6b382f09eaf5f54d0d6da34af18",
   "module:stats.py": "84a0f5fc72e123f9037622b4d13a0133268acfd257b87f7c4782fe7e3401c5b7",
   "module:study.py": "24287561036323b422dc251fac00faaf0b0b345b9b30620c38c2f160abb755bf",
   "module:summaries.py": "557f4295737e02444f1e82ed57bf2bda764f84fa56aa423ea393091438b0dd33",
   "module:survival.py": "782f6b292f80f5ebf0d02522a43f386b4b50210ede89cf79005cf554c9060b37",
   "module:x5.py": "45bd3f8c318b50f74a785d7febc028ad5ba1607c4c06f29f00588bd9e27f0ca7"
  },
  "generation": {
   "batch_invariant": true,
   "dtype": "bfloat16",
   "main_models": [
    "M1",
    "M2",
    "M3",
    "M4"
   ],
   "margins": {
    "delta_a": 0.03,
    "delta_gamma": 0.03,
    "delta_phi": 0.03
   },
   "max_model_len": 4096,
   "max_tokens": 32,
   "seed": 86,
   "temperature": 0.0,
   "tensor_parallel_size": 1
  },
  "plan_sources_sha256": {
   "annotation_guide_pdf": "db6115222a1976e8b3fb78726e1a2c1f016bb79dded43c5ab8d2f97626d486a0",
   "internal_plan_tex": "d4c71a229d79bda83fee7a5f458cab186e954fc0ad542a058aa6c3039954105a",
   "professor_proposal_tex": "98d8f5a0891ee6f958975bcf43157401bc1cdbd0072a8081dfdc9c72c0fff270"
  },
  "prereg_main_sha256": "a40666cb4dc10046b2af48c80619448025d750d138ebf0f3efa9512e6ea1b04a",
  "sets_and_prompts_sha256": {
   "e3_prompts": "05838e375cc74ff48aedf7d35fe209abb45e48a8057975dd727187606cb0748f",
   "primary": "96c9d93ed03faffe2f525fcaf2e70e085cecbb9911fd0381fbbbcffdaf803a7b",
   "x6": "a49ac0dec6ba97db04062611b4aa087d60da699092d7090a2530b921495a7f7f"
  },
  "setup_check": {
   "M1F": {
    "flips_usable": true,
    "identical": 200,
    "noise_floor_uncompressed": 0.0,
    "passed": true,
    "prompts": 200
   },
   "M3": {
    "flips_usable": true,
    "identical": 200,
    "noise_floor_uncompressed": 0.0,
    "passed": true,
    "prompts": 200
   },
   "M4": {
    "flips_usable": true,
    "identical": 200,
    "noise_floor_uncompressed": 0.0,
    "passed": true,
    "prompts": 200
   },
   "M5F": {
    "flips_usable": true,
    "identical": 200,
    "noise_floor_uncompressed": 0.0,
    "passed": true,
    "prompts": 200
   }
  },
  "setup_items_sha256": "2d74a4959ce3c8bcf1a97b307a4554683f5484feb0ae27b16b97327316288d69",
  "study": "main"
 }
}
```

## Addendum 1

Written 2026-11-29T19:43:34Z at git commit `ed4e4d4bc3daad79152d1e596930ab72946433ef`, before any run that uses the changed values. Decisions log: max_tokens deviation: 32 to 64 for all generation; setup check re-run at 64, all four models 200/200. Changed: config:generate, generation, module:gen.py, setup_check. The pre-commitment above is unchanged; every E3, E4 and X6 step checks the current code and settings against it with this addendum applied.

```json
{
 "addendum": 1,
 "changed": [
  "config:generate",
  "generation",
  "module:gen.py",
  "setup_check"
 ],
 "code_hash": "2d4ff8608798e7e06dccf8e30d9e261106882f2b1de4c11eaf41ec3872524954",
 "decision": "max_tokens deviation: 32 to 64 for all generation; setup check re-run at 64, all four models 200/200.",
 "git_commit": "ed4e4d4bc3daad79152d1e596930ab72946433ef",
 "plan_sources_sha256": {
  "annotation_guide_pdf": "db6115222a1976e8b3fb78726e1a2c1f016bb79dded43c5ab8d2f97626d486a0",
  "internal_plan_tex": "419ff307baae11630b1e063af0d7e91b86f5c1d78e243e2ae158e729d553cca2",
  "professor_proposal_tex": "98d8f5a0891ee6f958975bcf43157401bc1cdbd0072a8081dfdc9c72c0fff270"
 },
 "state_changes": {
  "frozen_sha256": {
   "config:compress": "acbca6f3e6538ff35ad2b85fc3c404c5bf8946b2508bc42c30e06e2766c6b686",
   "config:data": "77075909164c49bf68fec659fcece0b8f3286b2cd0267e9f194f9c421a5ea594",
   "config:e4": "9db683df1ba31a6cdb0fec57b5a0284491e84475b7f5a62b2e85e0b3320d8d97",
   "config:generate": "227abc3b6661e66b18144e2741cbc4ea728ce68726f53a15a84744f9c84cd4d2",
   "config:hypotheses": "6915aaafb4d14332c8756e555b52e99eea7c5132b53d8458a69a2e2e8312828e",
   "config:isolation": "208872a6933155a8d1507b1afb661d617e7172bbaaa967a9eb448c484b3dba29",
   "config:mechanism": "c08b6a6be82e02dcb90d77bce0421fababeace3c2d1068d40f0cdc8a8c08d462",
   "config:paths": "b9d00d688c877ec89486f3eb50253cefd4dd3999d972c2e7446f7be5ec410ca6",
   "config:render": "02689066dc24396b2f450086f1a8f3ae26bd96278c7a81a07670a54432afec63",
   "config:sample": "4106160ca80ff4f652a3c56854083722d597bd723a1cd9778ee60c18fc8626fb",
   "config:seed": "434c9b5ae514646bbd91b50032ca579efec8f22bf0b4aac12e65997c418e0dd6",
   "config:setup_check": "cedb3fcfdc276de6e628674584cd670b19c8ce82e6be0296b889447c42c37890",
   "config:stats": "1d6172f61e76b7c41e4f9b1e01c42a0aef364a28203766a8b8c3feeedc48187f",
   "config:study": "e4a9e4d8baa71a9d8ebf56ec8ae3ea1e82be9f96ae6fe89e36d701d4a5337f30",
   "config:x5": "de44254db9672bdd218272ebf610c8f21ad8b620a98cb71736ecf3586abb3769",
   "config:x6": "44b7012c2bd96c851390ec9809f9e0abbb625c1ec2ed56f627dc2955dc1e8cb7",
   "module:audit.py": "9ce35d1a1065cea05fe175944d6afae5567a86155efc42c1337f2c2bcb70935e",
   "module:compress.py": "2537049cede4e714c69eedf75e2e8ded32e1d8fab93985c18660079b89fb5eb3",
   "module:config.py": "4129fc8fb6fac88c9e628153cc5e5f048d9aae91d7f8f3cf1b6f02855a0e7b16",
   "module:data.py": "95f00831f021c1c4cbb7ae0b76b3a93c2b4349d8b939d176708ec40e55ad8c30",
   "module:gen.py": "97946a70bfb6f2bdd1704795e8cb33ba5f8c3f737831b86fb91307067bc0b5fd",
   "module:generate.py": "bbefcad732131cebbbca87a00f69f4bd231132b72f99acc40ffa5111bbfb865b",
   "module:isolation.py": "4cf955c1c9416ce000e2d09685c27a53034cfc335eddae0620fb922b5bd8444b",
   "module:lexicon.py": "976cd726e7d5d36636914b51f63565fca02a46bf60a939d28be9f3f3081eea27",
   "module:mechanism.py": "f178cfe8fd3902990e316ffecee0d34c323fecb9976512c69462f3b25248fe80",
   "module:metrics.py": "788e003322d809534d569ecbe48b97f5bd616bcadfc65e0ebe39ce3ec39f6c9d",
   "module:render.py": "54e2deeade4adb6d8a0596a7e4f203620f792c5a9dbc3a5d69138deb47c44d73",
   "module:score.py": "468a2d058463b500dc6c1873e4b7e6271157d6b382f09eaf5f54d0d6da34af18",
   "module:stats.py": "84a0f5fc72e123f9037622b4d13a0133268acfd257b87f7c4782fe7e3401c5b7",
   "module:study.py": "24287561036323b422dc251fac00faaf0b0b345b9b30620c38c2f160abb755bf",
   "module:summaries.py": "557f4295737e02444f1e82ed57bf2bda764f84fa56aa423ea393091438b0dd33",
   "module:survival.py": "782f6b292f80f5ebf0d02522a43f386b4b50210ede89cf79005cf554c9060b37",
   "module:x5.py": "45bd3f8c318b50f74a785d7febc028ad5ba1607c4c06f29f00588bd9e27f0ca7"
  },
  "generation": {
   "batch_invariant": true,
   "dtype": "bfloat16",
   "main_models": [
    "M1",
    "M2",
    "M3",
    "M4"
   ],
   "margins": {
    "delta_a": 0.03,
    "delta_gamma": 0.03,
    "delta_phi": 0.03
   },
   "max_model_len": 4096,
   "max_tokens": 64,
   "seed": 86,
   "temperature": 0.0,
   "tensor_parallel_size": 1
  },
  "setup_check": {
   "M1F": {
    "flips_usable": true,
    "identical": 200,
    "max_tokens": 64,
    "noise_floor_uncompressed": 0.0,
    "passed": true,
    "prompts": 200
   },
   "M3": {
    "flips_usable": true,
    "identical": 200,
    "max_tokens": 64,
    "noise_floor_uncompressed": 0.0,
    "passed": true,
    "prompts": 200
   },
   "M4": {
    "flips_usable": true,
    "identical": 200,
    "max_tokens": 64,
    "noise_floor_uncompressed": 0.0,
    "passed": true,
    "prompts": 200
   },
   "M5F": {
    "flips_usable": true,
    "identical": 200,
    "max_tokens": 64,
    "noise_floor_uncompressed": 0.0,
    "passed": true,
    "prompts": 200
   }
  }
 },
 "unit_tests": {
  "code_hash": "2d4ff8608798e7e06dccf8e30d9e261106882f2b1de4c11eaf41ec3872524954",
  "git_commit": "ed4e4d4bc3daad79152d1e596930ab72946433ef",
  "passed": true,
  "utc": "2026-11-29T19:35:32Z"
 },
 "written_utc": "2026-11-29T19:43:34Z"
}
```

## Addendum 2

Written 2026-11-30T07:14:35Z at git commit `c52560c31fb6f9d8524e9ff9d9b6050652f28a87`, before any run that uses the changed values. Decisions log: E6 ReDial code, settings and items frozen before any E6 run; decisions log: Code, E6. Changed: config:e6, e6_items_sha256, module:e6.py. The pre-commitment above is unchanged; every E3, E4, X6 and E6 step checks the current code and settings against it with this addendum applied.

```json
{
 "addendum": 2,
 "changed": [
  "config:e6",
  "e6_items_sha256",
  "module:e6.py"
 ],
 "code_hash": "176143210c8acf156b4d148406f348bb2e017214119ae697b254959535c72a9f",
 "decision": "E6 ReDial code, settings and items frozen before any E6 run; decisions log: Code, E6.",
 "git_commit": "c52560c31fb6f9d8524e9ff9d9b6050652f28a87",
 "plan_sources_sha256": {
  "annotation_guide_pdf": "db6115222a1976e8b3fb78726e1a2c1f016bb79dded43c5ab8d2f97626d486a0",
  "internal_plan_tex": "80c5e15d6b7834b7f6d3a1df0d58a790e2f54db348839dde9222e59904898cfe",
  "professor_proposal_tex": "12e21132438d7f3f469acd6a5a4218cc3c7a7a2af8ed5af53a94560c98448128"
 },
 "state_changes": {
  "e6_items_sha256": "039b9d73dd2ce2dfb9fc9b7cdd6e13a52950d692a6083a6389c7f052ae8370eb",
  "frozen_sha256": {
   "config:compress": "acbca6f3e6538ff35ad2b85fc3c404c5bf8946b2508bc42c30e06e2766c6b686",
   "config:data": "77075909164c49bf68fec659fcece0b8f3286b2cd0267e9f194f9c421a5ea594",
   "config:e4": "9db683df1ba31a6cdb0fec57b5a0284491e84475b7f5a62b2e85e0b3320d8d97",
   "config:e6": "915dbf6f25bf813e6bfa76cd0a902438801a1feb95721454f43ba99c08eaa0ca",
   "config:generate": "227abc3b6661e66b18144e2741cbc4ea728ce68726f53a15a84744f9c84cd4d2",
   "config:hypotheses": "6915aaafb4d14332c8756e555b52e99eea7c5132b53d8458a69a2e2e8312828e",
   "config:isolation": "208872a6933155a8d1507b1afb661d617e7172bbaaa967a9eb448c484b3dba29",
   "config:mechanism": "c08b6a6be82e02dcb90d77bce0421fababeace3c2d1068d40f0cdc8a8c08d462",
   "config:paths": "b9d00d688c877ec89486f3eb50253cefd4dd3999d972c2e7446f7be5ec410ca6",
   "config:render": "02689066dc24396b2f450086f1a8f3ae26bd96278c7a81a07670a54432afec63",
   "config:sample": "4106160ca80ff4f652a3c56854083722d597bd723a1cd9778ee60c18fc8626fb",
   "config:seed": "434c9b5ae514646bbd91b50032ca579efec8f22bf0b4aac12e65997c418e0dd6",
   "config:setup_check": "cedb3fcfdc276de6e628674584cd670b19c8ce82e6be0296b889447c42c37890",
   "config:stats": "1d6172f61e76b7c41e4f9b1e01c42a0aef364a28203766a8b8c3feeedc48187f",
   "config:study": "e4a9e4d8baa71a9d8ebf56ec8ae3ea1e82be9f96ae6fe89e36d701d4a5337f30",
   "config:x5": "de44254db9672bdd218272ebf610c8f21ad8b620a98cb71736ecf3586abb3769",
   "config:x6": "44b7012c2bd96c851390ec9809f9e0abbb625c1ec2ed56f627dc2955dc1e8cb7",
   "module:audit.py": "9ce35d1a1065cea05fe175944d6afae5567a86155efc42c1337f2c2bcb70935e",
   "module:compress.py": "2537049cede4e714c69eedf75e2e8ded32e1d8fab93985c18660079b89fb5eb3",
   "module:config.py": "4129fc8fb6fac88c9e628153cc5e5f048d9aae91d7f8f3cf1b6f02855a0e7b16",
   "module:data.py": "95f00831f021c1c4cbb7ae0b76b3a93c2b4349d8b939d176708ec40e55ad8c30",
   "module:e6.py": "36f50462234988b470b37ff100add9e7de91561e684013550778f6ea5d01976b",
   "module:gen.py": "97946a70bfb6f2bdd1704795e8cb33ba5f8c3f737831b86fb91307067bc0b5fd",
   "module:generate.py": "bbefcad732131cebbbca87a00f69f4bd231132b72f99acc40ffa5111bbfb865b",
   "module:isolation.py": "4cf955c1c9416ce000e2d09685c27a53034cfc335eddae0620fb922b5bd8444b",
   "module:lexicon.py": "976cd726e7d5d36636914b51f63565fca02a46bf60a939d28be9f3f3081eea27",
   "module:mechanism.py": "f178cfe8fd3902990e316ffecee0d34c323fecb9976512c69462f3b25248fe80",
   "module:metrics.py": "788e003322d809534d569ecbe48b97f5bd616bcadfc65e0ebe39ce3ec39f6c9d",
   "module:render.py": "54e2deeade4adb6d8a0596a7e4f203620f792c5a9dbc3a5d69138deb47c44d73",
   "module:score.py": "468a2d058463b500dc6c1873e4b7e6271157d6b382f09eaf5f54d0d6da34af18",
   "module:stats.py": "84a0f5fc72e123f9037622b4d13a0133268acfd257b87f7c4782fe7e3401c5b7",
   "module:study.py": "24287561036323b422dc251fac00faaf0b0b345b9b30620c38c2f160abb755bf",
   "module:summaries.py": "557f4295737e02444f1e82ed57bf2bda764f84fa56aa423ea393091438b0dd33",
   "module:survival.py": "782f6b292f80f5ebf0d02522a43f386b4b50210ede89cf79005cf554c9060b37",
   "module:x5.py": "45bd3f8c318b50f74a785d7febc028ad5ba1607c4c06f29f00588bd9e27f0ca7"
  }
 },
 "unit_tests": {
  "code_hash": "176143210c8acf156b4d148406f348bb2e017214119ae697b254959535c72a9f",
  "git_commit": "c52560c31fb6f9d8524e9ff9d9b6050652f28a87",
  "passed": true,
  "utc": "2026-11-30T05:03:51Z"
 },
 "written_utc": "2026-11-30T07:14:35Z"
}
```

## Addendum 3

Written 2026-11-30T20:07:52Z at git commit `038271d4c382ef46e0e240df1cc9d33ef5e4aefd`, before any run that uses the changed values. Decisions log: E6 corrections after the read-only check (problem text only; per-item logic answer sets; logic-label description) and X1 Indian English retention, frozen before either runs; the X4 and X4b check now hashes prereg_gen.md through addendum 2 only; decisions log: E6 correction (design, scoring, description), X1, X4 check of prereg_gen.md. Changed: config:e6, config:x1, module:e6.py, module:x1.py. The pre-commitment above is unchanged; every E3, E4, X6 and E6 step checks the current code and settings against it with this addendum applied.

```json
{
 "addendum": 3,
 "changed": [
  "config:e6",
  "config:x1",
  "module:e6.py",
  "module:x1.py"
 ],
 "code_hash": "00b6e5d3f24c919fb4492fdffa2b502542a7050b7ae3f52b98df49fff02eed3a",
 "decision": "E6 corrections after the read-only check (problem text only; per-item logic answer sets; logic-label description) and X1 Indian English retention, frozen before either runs; the X4 and X4b check now hashes prereg_gen.md through addendum 2 only; decisions log: E6 correction (design, scoring, description), X1, X4 check of prereg_gen.md.",
 "git_commit": "038271d4c382ef46e0e240df1cc9d33ef5e4aefd",
 "plan_sources_sha256": {
  "annotation_guide_pdf": "db6115222a1976e8b3fb78726e1a2c1f016bb79dded43c5ab8d2f97626d486a0",
  "internal_plan_tex": "7752a2db5ca84d1b303a3b13c983a1041e66d023e263ccd503d45a7087f61aa3",
  "professor_proposal_tex": "2b5abb866df1f803796dc6ac34d03d6e60d3d7ca0e555f8fc775deb26c412616"
 },
 "state_changes": {
  "frozen_sha256": {
   "config:compress": "acbca6f3e6538ff35ad2b85fc3c404c5bf8946b2508bc42c30e06e2766c6b686",
   "config:data": "77075909164c49bf68fec659fcece0b8f3286b2cd0267e9f194f9c421a5ea594",
   "config:e4": "9db683df1ba31a6cdb0fec57b5a0284491e84475b7f5a62b2e85e0b3320d8d97",
   "config:e6": "38eecb84de64102e94e0d48e1101d377c7dd94093fee61c1d03ed3f093c6523f",
   "config:generate": "227abc3b6661e66b18144e2741cbc4ea728ce68726f53a15a84744f9c84cd4d2",
   "config:hypotheses": "6915aaafb4d14332c8756e555b52e99eea7c5132b53d8458a69a2e2e8312828e",
   "config:isolation": "208872a6933155a8d1507b1afb661d617e7172bbaaa967a9eb448c484b3dba29",
   "config:mechanism": "c08b6a6be82e02dcb90d77bce0421fababeace3c2d1068d40f0cdc8a8c08d462",
   "config:paths": "b9d00d688c877ec89486f3eb50253cefd4dd3999d972c2e7446f7be5ec410ca6",
   "config:render": "02689066dc24396b2f450086f1a8f3ae26bd96278c7a81a07670a54432afec63",
   "config:sample": "4106160ca80ff4f652a3c56854083722d597bd723a1cd9778ee60c18fc8626fb",
   "config:seed": "434c9b5ae514646bbd91b50032ca579efec8f22bf0b4aac12e65997c418e0dd6",
   "config:setup_check": "cedb3fcfdc276de6e628674584cd670b19c8ce82e6be0296b889447c42c37890",
   "config:stats": "1d6172f61e76b7c41e4f9b1e01c42a0aef364a28203766a8b8c3feeedc48187f",
   "config:study": "e4a9e4d8baa71a9d8ebf56ec8ae3ea1e82be9f96ae6fe89e36d701d4a5337f30",
   "config:x1": "263ada47bcd9e762c9a42c1f110ebdf4390256ef128de33cf36ddb9abe634e7a",
   "config:x5": "de44254db9672bdd218272ebf610c8f21ad8b620a98cb71736ecf3586abb3769",
   "config:x6": "44b7012c2bd96c851390ec9809f9e0abbb625c1ec2ed56f627dc2955dc1e8cb7",
   "module:audit.py": "9ce35d1a1065cea05fe175944d6afae5567a86155efc42c1337f2c2bcb70935e",
   "module:compress.py": "2537049cede4e714c69eedf75e2e8ded32e1d8fab93985c18660079b89fb5eb3",
   "module:config.py": "4129fc8fb6fac88c9e628153cc5e5f048d9aae91d7f8f3cf1b6f02855a0e7b16",
   "module:data.py": "95f00831f021c1c4cbb7ae0b76b3a93c2b4349d8b939d176708ec40e55ad8c30",
   "module:e6.py": "18a9c1ad5269ba74afea6411b265c5296a307cfb887ff70085d59995766949b6",
   "module:gen.py": "97946a70bfb6f2bdd1704795e8cb33ba5f8c3f737831b86fb91307067bc0b5fd",
   "module:generate.py": "bbefcad732131cebbbca87a00f69f4bd231132b72f99acc40ffa5111bbfb865b",
   "module:isolation.py": "4cf955c1c9416ce000e2d09685c27a53034cfc335eddae0620fb922b5bd8444b",
   "module:lexicon.py": "976cd726e7d5d36636914b51f63565fca02a46bf60a939d28be9f3f3081eea27",
   "module:mechanism.py": "f178cfe8fd3902990e316ffecee0d34c323fecb9976512c69462f3b25248fe80",
   "module:metrics.py": "788e003322d809534d569ecbe48b97f5bd616bcadfc65e0ebe39ce3ec39f6c9d",
   "module:render.py": "54e2deeade4adb6d8a0596a7e4f203620f792c5a9dbc3a5d69138deb47c44d73",
   "module:score.py": "468a2d058463b500dc6c1873e4b7e6271157d6b382f09eaf5f54d0d6da34af18",
   "module:stats.py": "84a0f5fc72e123f9037622b4d13a0133268acfd257b87f7c4782fe7e3401c5b7",
   "module:study.py": "24287561036323b422dc251fac00faaf0b0b345b9b30620c38c2f160abb755bf",
   "module:summaries.py": "557f4295737e02444f1e82ed57bf2bda764f84fa56aa423ea393091438b0dd33",
   "module:survival.py": "782f6b292f80f5ebf0d02522a43f386b4b50210ede89cf79005cf554c9060b37",
   "module:x1.py": "4dd58df69d72610ea8c27125423727aab05b86957cd7b52d7886af228f26212b",
   "module:x5.py": "45bd3f8c318b50f74a785d7febc028ad5ba1607c4c06f29f00588bd9e27f0ca7"
  }
 },
 "unit_tests": {
  "code_hash": "00b6e5d3f24c919fb4492fdffa2b502542a7050b7ae3f52b98df49fff02eed3a",
  "git_commit": "038271d4c382ef46e0e240df1cc9d33ef5e4aefd",
  "passed": true,
  "utc": "2026-11-30T20:04:06Z"
 },
 "written_utc": "2026-11-30T20:07:52Z"
}
```
