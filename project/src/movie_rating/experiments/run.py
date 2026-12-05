"""Run real experiments and persist progress/results for the local website."""

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from datetime import UTC, datetime
from uuid import uuid4

import numpy as np
import pandas as pd
from movie_rating.experiments.devices import DEVICE_CHOICES, check_device_available, device_parameter_grids

from movie_rating.experiments import (
    ALGORITHM_IDS,
    SPLIT_STRATEGY,
    SVD_GENRE_TAG_METHOD,
    SVD_METHOD_NAMES,
    resolve_improvement_method,
)
from movie_rating.experiments.data import (
    CV_FOLDS,
    RATING_DTYPES,
    load_independent_test,
    split_data,
)
from movie_rating.experiments.jobs import (
    append_event,
    experiment_run_name,
    valid_run_id,
    write_json,
)
from movie_rating.settings import load_settings


def prepare_sample(directory, max_users, seed, report, sample_size=None):
    """Sample complete user histories by rating budget or legacy user limit."""
    source = directory / "ratings.csv"
    user_counts, original_ratings = {}, 0
    for chunk in pd.read_csv(source, usecols=["userId"], dtype={"userId": "int32"},
                             chunksize=500_000):
        users_in_chunk, counts_in_chunk = np.unique(chunk.userId.to_numpy(), return_counts=True)
        for user_id, count in zip(users_in_chunk, counts_in_chunk):
            user_counts[int(user_id)] = user_counts.get(int(user_id), 0) + int(count)
        original_ratings += len(chunk)
        report("data", f"Scanning user IDs: {original_ratings:,} ratings")
    universe = np.asarray(sorted(user_counts), dtype=np.int32)
    if sample_size == "all":
        selected = universe
    elif sample_size == "250k":
        target_ratings = 250_000
        candidates = np.random.default_rng(seed).permutation(universe)
        selected_users = []
        selected_ratings = 0
        for user_id in candidates:
            history_size = user_counts[int(user_id)]
            if selected_ratings + history_size <= target_ratings:
                selected_users.append(user_id)
                selected_ratings += history_size
            if selected_ratings == target_ratings:
                break
        selected = np.sort(np.asarray(selected_users, dtype=np.int32))
    else:
        selected = (np.sort(np.random.default_rng(seed).choice(
            universe, min(max_users, len(universe)), replace=False)) if max_users else universe)
    frames = []
    for index, chunk in enumerate(pd.read_csv(source, dtype=RATING_DTYPES, chunksize=500_000)):
        use_all_ratings = sample_size == "all" or (sample_size is None and max_users == 0)
        subset = chunk if use_all_ratings else chunk.loc[chunk.userId.isin(selected)]
        if not subset.empty:
            frames.append(subset)
        report("data", f"Loading complete user histories: chunk {index + 1}")
    ratings = pd.concat(frames, ignore_index=True)
    movies = pd.read_csv(directory / "movies.csv", dtype={"movieId": "int32"})
    splits = split_data(ratings)
    provenance = {
        "mode": "sampled_users" if len(selected) < len(universe) else "all_users",
        "seed": seed, "requested_users": max_users if sample_size is None and max_users else None,
        "sample_size": sample_size,
        "split_strategy": SPLIT_STRATEGY,
        "requested_ratings": 250_000 if sample_size == "250k" else None,
        "selected_users": len(selected), "source_users": len(universe),
        "source_ratings": original_ratings, "sampled_ratings": len(ratings),
        "selected_user_ids": selected.tolist(),
        "sample_sha256": hashlib.sha256(
            pd.util.hash_pandas_object(ratings, index=False).values.tobytes()).hexdigest(),
        "source": str(directory),
        "files": {name: {"bytes": (directory / name).stat().st_size,
                         "mtime_ns": (directory / name).stat().st_mtime_ns}
                  for name in ("ratings.csv", "movies.csv")},
    }
    return splits, movies, provenance


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-users", type=int, default=1000, help="0 uses all users")
    parser.add_argument("--sample-size", choices=["250k", "all"],
                        help="Rating sample preset; all uses the complete dataset")
    parser.add_argument("--variant", choices=["baseline", "improved", "both"], default="both")
    parser.add_argument("--improvement-method", choices=SVD_METHOD_NAMES,
                        help="One method for improved or both (default: svd_aupd)")
    parser.add_argument("--refit-85", action="store_true")
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto",
                        help="Execution backend for SVD/NCF/XGBoost; Linear Regression uses CPU")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id")
    parser.add_argument("--prepared-from", help="Reuse the exact saved splits of an earlier run")
    parser.add_argument("--queued", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHM_IDS)
    args = parser.parse_args()
    if args.max_users < 0 or args.seed < 0:
        parser.error("max-users and seed must be nonnegative")
    requested = args.algorithms or (["svd"] if args.variant == "improved" else ALGORITHM_IDS)
    if len(requested) != len(set(requested)):
        parser.error("algorithms must be unique")
    algorithms = [name for name in ALGORITHM_IDS if name in requested]
    if args.variant == "improved" and algorithms != ["svd"]:
        parser.error("Improved experiments support SVD only.")
    if args.variant == "both" and "svd" not in algorithms:
        parser.error("Combined experiments need SVD for the improved variant.")
    try:
        improvement_method = resolve_improvement_method(args.variant, args.improvement_method)
    except ValueError as error:
        parser.error(str(error))
    settings = load_settings()
    root = settings.artifacts_dir / "experiments"
    run_id = args.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%S-") + uuid4().hex[:8]
    if not valid_run_id(run_id):
        parser.error("Invalid run ID")
    folder = root / run_id
    if args.queued:
        job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
        queued_method = resolve_improvement_method(job["variant"], job.get("improvement_method"))
        if (job["status"] != "queued" or job["variant"] != args.variant
                or job["algorithms"] != algorithms
                or job.get("sample_size") != args.sample_size
                or job.get("refit_85", False) != args.refit_85
                or job.get("device", "auto") != args.device
                or queued_method != improvement_method
                or job.get("split_strategy", SPLIT_STRATEGY) != SPLIT_STRATEGY):
            parser.error("Queued job does not match this request")
    else:
        folder.mkdir(parents=True, exist_ok=False)
        job = {"id": run_id, "created_at": datetime.now(UTC).isoformat(),
               "name": experiment_run_name(
                   args.variant, algorithms, args.sample_size, improvement_method, args.device)
               or run_id}
    test_data_source = job.get("test_data_source", "original_split")
    if test_data_source not in {"original_split", "independent_csv"}:
        parser.error("Unknown Test data source")
    upload_path = folder / "independent-test-upload.csv"
    if test_data_source == "independent_csv" and (
            args.variant != "baseline" or not upload_path.is_file()):
        parser.error("Independent CSV Test requires a baseline run and an uploaded CSV")
    job.update(status="running", stage="data", progress=0, variant=args.variant,
               max_users=args.max_users if args.sample_size is None else None,
               sample_size=args.sample_size, seed=args.seed, algorithms=algorithms,
               refit_85=args.refit_85, device=args.device, split_strategy=SPLIT_STRATEGY,
               test_data_source=test_data_source,
               started_at=datetime.now(UTC).isoformat(),
               pid=os.getpid(), message="Preparing dataset")
    if improvement_method is not None:
        job["improvement_method"] = improvement_method
    variants = ["baseline", "improved"] if args.variant == "both" else [args.variant]
    algorithms_by_variant = {
        variant: ["svd"] if variant == "improved" else algorithms for variant in variants
    }
    variant_index = 0
    last_write = 0.0
    fits_completed = {}
    total_fits = {}

    def report(stage, message):
        nonlocal last_write
        fraction = 0.0
        if ":" in stage:
            phase, algorithm = stage.split(":", 1)
            running_algorithms = algorithms_by_variant[variants[variant_index]]
            offset = running_algorithms.index(algorithm)
            key = (variant_index, algorithm)
            if phase == "search" and message == f"{algorithm}: fit completed":
                fits_completed[key] = fits_completed.get(key, 0) + 1
            job["search_counts"] = {
                "algorithm": algorithm, "fits_completed": fits_completed.get(key, 0),
                "fits_planned": total_fits.get(key, 0),
            }
            search_fraction = 0.75 * fits_completed.get(key, 0) / total_fits.get(key, 1)
            fraction = (offset + {"search": search_fraction, "validation": search_fraction + 0.05,
                                  "finished": 1.0, "refit": 0.95}[phase]) / len(running_algorithms)
        elif stage in {"train", "test"}:
            fraction = 0.98
        progress = (10 + 88 * (variant_index + fraction) / len(variants)
                    if stage != "data" else 2)
        changed = job["stage"] != stage
        job.update(stage=stage, message=message, progress=max(job["progress"], int(progress)),
                   updated_at=datetime.now(UTC).isoformat())
        append_event(folder, stage, message)
        if changed or time.monotonic() - last_write >= 0.5:
            write_json(folder / "job.json", job)
            last_write = time.monotonic()
            print(f"[{job['updated_at']}] {job.get('current_variant', 'data')} | {message}",
                  flush=True)

    try:
        write_json(folder / "job.json", job)
        data = folder / "data"
        data.mkdir(exist_ok=True)
        report("data", f"Requested training device: {args.device}")
        check_device_available(args.device, algorithms)
        independent_test = None
        independent_test_metadata = None
        if test_data_source == "independent_csv":
            report("data", "Loading the independent CSV Test set")
            independent_test = load_independent_test(upload_path)
            independent_test.to_parquet(data / "independent_test.parquet", index=False)
            upload_path.unlink(missing_ok=True)
        report("data", "Preparing shared Train/Validation/Test data")
        if args.prepared_from:
            if not valid_run_id(args.prepared_from):
                raise ValueError("Invalid prepared run ID")
            previous = root / args.prepared_from
            splits = {name: pd.read_parquet(previous / "data" / f"{name}.parquet")
                      for name in ("train", "validation", "test")}
            movies = pd.read_parquet(previous / "data/movies.parquet")
            provenance = json.loads((previous / "provenance.json").read_text(encoding="utf-8"))
            saved_strategy = provenance.get("split_strategy", SPLIT_STRATEGY)
            if saved_strategy != SPLIT_STRATEGY:
                raise ValueError("Prepared data uses a different temporal split strategy.")
            split_report = provenance.get("split_report") or {}
            split_report.setdefault("strategy", saved_strategy)
            for frame in splits.values():
                frame.attrs["split_report"] = split_report
            provenance["prepared_from"] = args.prepared_from
            report("data", f"Reusing saved splits: {args.prepared_from}")
        else:
            splits, movies, provenance = prepare_sample(
                settings.dataset_dir, args.max_users, args.seed, report,
                sample_size=args.sample_size)
        tag_source = None
        provenance.pop("tags_sha256", None)
        if improvement_method == SVD_GENRE_TAG_METHOD:
            from movie_rating.experiments.algorithms.svd.genre_tags import TagFeatureSource

            report("data", "Loading movie tag events for fold-specific feature snapshots")
            tags_path = settings.dataset_dir / "tags.csv"
            with tags_path.open("rb") as source:
                provenance["tags_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
            tags = pd.read_csv(tags_path, usecols=["movieId", "tag", "timestamp"],
                               dtype={"movieId": "int32", "timestamp": "int64", "tag": "string"},
                               keep_default_na=False)
            tag_source = TagFeatureSource(tags)
            tag_source.tags.to_parquet(data / "tags.parquet", index=False)
        provenance["split_report"] = splits["train"].attrs["split_report"]
        provenance["split_strategy"] = SPLIT_STRATEGY
        original_test_rows = splits["test"][list(RATING_DTYPES)].sort_values(
            ["userId", "movieId"], kind="stable")
        original_test_sha256 = hashlib.sha256(
            pd.util.hash_pandas_object(original_test_rows, index=False).values.tobytes()
        ).hexdigest()
        if independent_test is not None:
            provenance["test_ratings"] = int(len(independent_test))
            provenance["test_sha256"] = job["external_test_sha256"]
            provenance["test_evaluation"] = {
                "source": "independent_csv",
                "ratings": int(len(independent_test)),
                "users": int(independent_test.userId.nunique()),
                "file_name": job["external_test_filename"],
                "file_sha256": job["external_test_sha256"],
                "file_bytes": job["external_test_bytes"],
            }
        else:
            provenance["test_ratings"] = int(len(splits["test"]))
            provenance["test_sha256"] = original_test_sha256
            provenance["test_evaluation"] = {
                "source": "original_split",
                "ratings": int(len(splits["test"])),
                "users": int(splits["test"].userId.nunique()),
                "sha256": original_test_sha256,
            }
        provenance["original_split_test_sha256"] = original_test_sha256
        included_users = pd.Index(splits["train"].userId.unique())
        for name in ("validation", "test"):
            included_users = included_users.union(splits[name].userId.unique())
        provenance["included_users"] = int(len(included_users))
        provenance["included_ratings"] = sum(len(frame) for frame in splits.values())
        for name, frame in splits.items():
            frame.to_parquet(data / f"{name}.parquet", index=False)
        movies.to_parquet(data / "movies.parquet", index=False)
        job["scope"] = {key: value for key, value in provenance.items()
                        if key not in {"selected_user_ids", "files"}}
        write_json(folder / "provenance.json", provenance)
        from sklearn.model_selection import ParameterGrid

        from movie_rating.experiments.algorithms import ALGORITHM_REGISTRY
        from movie_rating.experiments.config import (
            default_parameter_grids,
            svd_search_grid,
        )
        from movie_rating.experiments.runner import run_experiment

        grids = {}
        for variant in variants:
            method = improvement_method if variant == "improved" else None
            available_grids = default_parameter_grids(variant, improvement_method=method)
            grids[variant] = device_parameter_grids(
                {name: available_grids[name] for name in algorithms_by_variant[variant]}, args.device)
        for index, variant in enumerate(variants):
            for parameters in grids[variant].values():
                parameters["seed"] = [args.seed]
            for algorithm, grid in grids[variant].items():
                search_grid = svd_search_grid(grid)[1] if variant == "improved" else grid
                extra_refit = (
                    0 if ALGORITHM_REGISTRY[variant][algorithm].supports_early_stopping else 1
                )
                total_fits[index, algorithm] = (
                    len(ParameterGrid(search_grid)) * CV_FOLDS + extra_refit
                )
        # Freeze both variants' grids before either variant accesses Test.
        configuration = {
            "grids": grids, "refit_85": args.refit_85, "device": args.device,
            "split_strategy": SPLIT_STRATEGY,
            "test_data_source": test_data_source,
        }
        if independent_test is not None:
            configuration["external_test_sha256"] = job["external_test_sha256"]
        if improvement_method is not None:
            configuration["improvement_method"] = improvement_method
        write_json(folder / "configuration.json", configuration)
        results = {}
        for variant_index, variant in enumerate(variants):
            job["current_variant"] = variant
            results[variant] = run_experiment(
                splits, movies, grids[variant], variant=variant,
                refit_train_validation=args.refit_85, n_jobs=1, report=report,
                algorithms=algorithms_by_variant[variant],
                independent_test=(independent_test if variant == "baseline" else None),
                model_directory=folder / "recommendation_models",
                tag_source=tag_source if variant == "improved" else None,
            )
            write_json(folder / f"{variant}.json", results[variant])
        completed = datetime.now(UTC).isoformat()
        result = {"id": run_id, "created_at": job["created_at"], "completed_at": completed,
                  "scope": job["scope"], "variants": results}
        write_json(folder / "result.json", result)
        write_json(root / "latest.json", {"id": run_id})
        job.update(status="completed", stage="completed", progress=100,
                   message="Experiment completed", completed_at=completed)
        append_event(folder, "completed", "Experiment completed; results saved.")
        write_json(folder / "job.json", job)
        print(f"RESULT: {folder / 'result.json'}", flush=True)
    except Exception as error:
        upload_path.unlink(missing_ok=True)
        job.update(status="failed", stage="failed", message=str(error),
                   updated_at=datetime.now(UTC).isoformat(),
                   completed_at=datetime.now(UTC).isoformat())
        (folder / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        append_event(folder, "failed", str(error))
        write_json(folder / "job.json", job)
        raise


if __name__ == "__main__":
    main()
