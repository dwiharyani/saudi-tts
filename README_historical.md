# Saudi Arabic: From Textual Emotion to Acoustic Emotion

Static research-evidence website, snapshot 4 December 2026. Open `index.html` locally; charts and filters work offline, without dependencies or an API. The site is in English for research sharing. Results are exploratory, not a registered confirmatory experiment. Only Saudi SER is used as the natural benchmark.

## Publish on GitHub Pages

1. Extract this ZIP. Create a GitHub repository, e.g. `saudi-emotion-evidence`. Review data rights and choose repository visibility before publishing.
2. In a Mac terminal, change into the extracted folder (the directory containing `index.html`).

```bash
git init -b main
git add .
git commit -m "Publish Saudi Arabic emotional speech evidence dashboard"
git remote add origin https://github.com/YOUR_USERNAME/saudi-emotion-evidence.git
git push -u origin main
```

3. GitHub repository **Settings → Pages → Build and deployment → Deploy from a branch**, choose `main` and `/ (root)`, then Save. Expected URL: `https://YOUR_USERNAME.github.io/saudi-emotion-evidence/`. GitHub Pages has not been deployed by this package.

## Files

- `index.html`, `assets/style.css`, `assets/app.js`, `assets/data.js`: responsive offline dashboard, no third-party scripts.
- `data/`: aggregate acoustic and SER results, statistical tests, feature mapping, fold/exclusion audit, and provenance. `assets/data.js` is generated from these source results rather than fetched over HTTP, for offline use.
- `protocol/saudi_ser_cv.py`: original fixed-parameter CatBoost CV training script; requires the private feature archive and dependencies.
- `protocol/statistics.py`: rebuild aggregate statistics and embedded dashboard data directly from the two source ZIPs (requires NumPy, pandas, SciPy, scikit-learn). Rebuild into a new directory to compare results before replacing public files.

```bash
python -m pip install numpy pandas scipy scikit-learn catboost
python protocol/statistics.py /path/to/Saudi_Acoustic_Fidelity_V3.zip /path/to/Saudi_SER_5Fold_Results.zip ./rebuild
python protocol/saudi_ser_cv.py /path/to/Saudi_Acoustic_Fidelity_V3.zip ./ser_reproduction
```

CatBoost 1.2.8 and scikit-learn 1.8.0 were used in the original SER run (see `data/model_config.json`). Bootstrap seed 42 and 10,000 resamples are used in the website recalculation. The original acoustic summary used all valid features and non-pilot natural standard deviations. The sensitivity analysis recalculates scaling on the retained natural set. McNemar accuracy tests are exact paired tests on fixed OOF predictions, not tests of Macro-F1 or independent folds. Speaker clustering is unknown; all inference is exploratory.

## Publication boundaries

This is a public-oriented evidence package, not a raw-data release. It omits audio, transcripts, raw per-record features, individual predictions, models and HPC paths. Fold and exclusion tables retain only corpus IDs. Verify original dataset terms and permission before public distribution, especially if adding audio examples or derived individual records. The source archive SHA-256 hashes are recorded in `data/source_provenance.json`. Generation history relies on supplied logs and discussion; the full raw generation archive was not included. ElevenLabs, verified speaker matching, independent-text synthesis, ASR and XAI are explicitly pending. An unvalidated independent text draft is now available separately. The study’s earlier cross-OS website could not be inspected, so the style is newly designed rather than an exact reproduction.

## V4 update
This is a full replacement snapshot for the existing GitHub Pages root. Copy files over the current repository, inspect `git diff`, commit and push. Historical V1–V3 acoustic tables remain; the SER matrix and confusion explorer now cover all six conditions. New aggregate tables are derived from run_49518.zip, Fish_Full_V4_Analysis.zip, Fish_V4_Pilot_SER_Results.zip and the diagnostic archive. Raw transcripts, individual predictions, model files, and internal paths are excluded. V4 remains exploratory. The new independent text draft and ElevenLabs pilot manifest are distributed separately and are not automatically published.

The private source archives must be placed together in one input directory for V4 reproducibility. Run `python protocol/analyze_full_v4.py /path/to/input_directory` and then `python protocol/statistics_v4.py /path/to/input_directory`. This writes or reuses `full_v4_analysis` within that input directory. Use a fresh copy to avoid reusing stale models. These scripts retain the actual experimental calculation logic with a configurable root; they are not a bundled raw-data release.

## Cross-engine classic redesign (4 December 2026)
The new `index.html` is the complete cross-engine results dashboard. `fish-history.html` preserves the original V4 snapshot and all earlier interactive analyses, now with a classic neutral theme. Its statements about pending ElevenLabs work describe that historical snapshot only. New charts are rendered from aggregate CSVs embedded in `assets/cross-data.js`, using no external libraries. No source data was re-estimated for this redesign. The full matrix supports all 64 single-domain combinations and the confusion explorer supports all 71 scenarios including augmentation; gender scopes, metric controls, and counts/row percentages are interactive. The two-column comparison uses the recorded confusion counts (not manually transcribed figures). The acoustic forest plot reverses the source Fish-minus-ElevenLabs sign for readability. Source archive hashes are available in `data/cross_engine_provenance.json`.

Copy the ZIP contents over the existing repository root (do not create a new repository), inspect changes, and push. Old files remain; no files need deletion. Latest aggregate evidence is in `data/cross_engine_*` and `data/controlled_pilot_*`. `protocol/cross_engine/` and `protocol/controlled_pilot.py` retain the analysis logic with local working-directory paths; they need the private original archives and are not independently rerun by the website. No private raw records or API keys are included. Original dataset terms and publication permissions still require review. Deployment has not been performed here.

## Cream–maroon edition
Visual update to main and historical pages; no experiment CSV, data bundle or protocol script changed. Added a Neutral diagnostic note using existing audited predictions and a proposed, unexecuted calibration.

## Cream–maroon motion edition
Adds self-contained CSS/SVG conceptual animations to the main page: hero waveform illustration and seven explanatory diagrams. No animation represents measured signals or new results. Pause/resume control, automatic off-screen pausing and OS reduced-motion preference supported. Existing data bundles, protocol scripts, chart logic and historical archive are unchanged.
