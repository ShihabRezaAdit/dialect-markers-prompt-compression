# Main-study pre-commitment 3: the X4 mitigation (Idea 86)

Written 2026-11-29T20:45:30Z at git commit `f64ed870fb8a5aea3284aa1805054e771dd743f1`. Committed after the X4 smoke check passed and before any X4 text is compressed for the study or any X4 answer is generated. It freezes X4's own modules (x4.py, protect.py) and its configuration section, records the smoke-check result and the SHA-256 of pre-commitments 1 and 2, whose frozen code X4 also uses (decisions log: generation pre-commitment split). X4 is exploratory. Any change after this point is logged in the decisions log and reported.

```json
{
 "meta": {
  "git_commit": "f64ed870fb8a5aea3284aa1805054e771dd743f1",
  "unit_tests": {
   "code_hash": "e8767eb6d8d41756ef4d7ceefd502b5647f9e2ca7f4295591096633e38cbfba3",
   "git_commit": "f64ed870fb8a5aea3284aa1805054e771dd743f1",
   "passed": true,
   "utc": "2026-11-29T20:45:26Z"
  },
  "written_utc": "2026-11-29T20:45:30Z"
 },
 "state": {
  "code_hash": "e8767eb6d8d41756ef4d7ceefd502b5647f9e2ca7f4295591096633e38cbfba3",
  "config_hash": "3899f4e65a32c17b18b6c94ef38ad40fbebf11fb5ba1a80052ce5e9832768862",
  "experiments": [
   "X4"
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
   "config:x4": "e8de9f484921ddc829f58147dac2d949dbc003443070c67970b54ba5a7ec23b2",
   "module:protect.py": "60205d99ff85666879f90d90f99de392a8c16ba75ed8952978359c46fcdce33e",
   "module:x4.py": "9cdf9d595a165ff5db81d5d8b422d966c435f27c859710065d79754064b1fcd0"
  },
  "plan_sources_sha256": {
   "annotation_guide_pdf": "db6115222a1976e8b3fb78726e1a2c1f016bb79dded43c5ab8d2f97626d486a0",
   "internal_plan_tex": "634fd8f57e167ce35b3ebe8163923aa44888f320b5ead2a54e35b7191c6d4713",
   "professor_proposal_tex": "98d8f5a0891ee6f958975bcf43157401bc1cdbd0072a8081dfdc9c72c0fff270"
  },
  "prereg_gen_sha256": "8d17bbd5918bc4156c9bdc8455ce39cbaef9a2bfd61fa7db755b6cf75eca8051",
  "prereg_main_sha256": "a40666cb4dc10046b2af48c80619448025d750d138ebf0f3efa9512e6ea1b04a",
  "study": "main",
  "x4_smoke": {
   "L1": {
    "all_markers_at_own_position": 16,
    "all_markers_separate_words": 9,
    "all_protected_kept_by_package": 20,
    "decisions_not_read": 0,
    "failed": 0,
    "keep_rate_diff": 0.0013818818582420622,
    "keep_rate_protected": 0.5167945070899046,
    "keep_rate_unprotected": 0.5154126252316625,
    "passed": true,
    "texts": 20
   },
   "L2": {
    "all_markers_at_own_position": 18,
    "all_markers_separate_words": 18,
    "all_protected_kept_by_package": 20,
    "decisions_not_read": 0,
    "failed": 0,
    "keep_rate_diff": 0.012475239332572663,
    "keep_rate_protected": 0.48399217263756417,
    "keep_rate_unprotected": 0.4715169333049915,
    "passed": true,
    "texts": 20
   },
   "SC": {
    "all_markers_at_own_position": 20,
    "all_markers_separate_words": 17,
    "all_protected_kept_by_package": 20,
    "decisions_not_read": 0,
    "failed": 0,
    "keep_rate_diff": 0.013786672309109349,
    "keep_rate_protected": 0.6345751168852943,
    "keep_rate_unprotected": 0.620788444576185,
    "passed": true,
    "texts": 20
   }
  }
 }
}
```
