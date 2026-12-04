"""Trackio logging for inner runs, persisted to a private Hugging Face bucket.

Each job logs to its own trackio project, so concurrent jobs never overwrite each other's database in the bucket.
`pull` downloads every project into the local trackio directory, where `trackio show` lists them.
"""

import argparse

import trackio
from trackio import bucket_storage


class Tracker:
    """Trackio runs of one job, uploaded to `bucket_id` by `upload`. With no project it logs nothing."""

    def __init__(self, project: str | None, bucket_id: str | None):
        self.project = project
        self.bucket_id = bucket_id
        self._runs: list[trackio.Run] = []

    def run(self, name: str, group: str, config: dict) -> "trackio.Run | None":
        if self.project is None:
            return None
        run = trackio.init(
            project=self.project, name=name, group=group, config=config, auto_log_gpu=False, auto_log_cpu=False
        )
        self._runs.append(run)
        return run

    def upload(self) -> None:
        for run in self._runs:
            run.finish()
        if self.project is not None and self.bucket_id is not None:
            bucket_storage.create_bucket_if_not_exists(self.bucket_id, private=True)
            bucket_storage.upload_project_to_bucket(self.project, self.bucket_id)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download every inner-run trackio project from the bucket.")
    parser.add_argument("bucket_id")
    args = parser.parse_args()
    bucket_storage.download_bucket_to_trackio_dir(args.bucket_id)
    print(f"downloaded to {bucket_storage.TRACKIO_DIR}; view with: trackio show")  # noqa: T201


if __name__ == "__main__":
    main()
