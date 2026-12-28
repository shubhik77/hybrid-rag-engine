"""Source loaders for local filesystems and AWS S3 prefixes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import boto3

from hybrid_rag.models import RawDocument

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt", ".json", ".html", ".htm"}


class LocalDirectoryLoader:
    """Recursively loads supported documents from a local directory."""

    def __init__(
        self,
        extensions: set[str] | None = None,
        tenant_id: Optional[str] = None,
        default_tags: Optional[list[str]] = None,
    ) -> None:
        self.extensions = extensions or SUPPORTED_EXTENSIONS
        self.tenant_id = tenant_id
        self.default_tags = list(default_tags or [])

    def load(self, directory: str | Path) -> list[RawDocument]:
        """Load all matching documents under ``directory`` sorted deterministically."""
        root = Path(directory)
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"Corpus directory not found: {root}")

        documents: list[RawDocument] = []
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in self.extensions:
                continue
            rel_path = path.relative_to(root).as_posix()
            doc_id = path.stem if "/" not in rel_path else rel_path.rsplit(".", 1)[0].replace("/", "__")
            content = path.read_text(encoding="utf-8")
            metadata: dict[str, Any] = {
                "source_type": "filesystem",
                "source_path": rel_path,
                "tags": list(self.default_tags),
            }
            if self.tenant_id:
                metadata["tenant_id"] = self.tenant_id

            documents.append(
                RawDocument(
                    doc_id=doc_id,
                    content=content,
                    content_type="auto",
                    filename=path.name,
                    metadata=metadata,
                )
            )
        return documents


class S3PrefixLoader:
    """Loads documents from an AWS S3 bucket and prefix using boto3.

    Accepts an injectable ``s3_client`` so tests can supply a mock or stub client
    without requiring live AWS credentials.
    """

    def __init__(
        self,
        s3_client: Any | None = None,
        region_name: str = "us-east-1",
        extensions: set[str] | None = None,
    ) -> None:
        self._s3_client = s3_client
        self._region_name = region_name
        self.extensions = extensions or SUPPORTED_EXTENSIONS

    @property
    def client(self) -> Any:
        if self._s3_client is None:
            self._s3_client = boto3.client("s3", region_name=self._region_name)
        return self._s3_client

    def load(
        self,
        bucket: str,
        prefix: str = "",
        tenant_id: Optional[str] = None,
        tags: Optional[list[str]] = None,
        max_objects: int = 500,
    ) -> list[RawDocument]:
        """List and download supported objects under ``s3://{bucket}/{prefix}``."""
        documents: list[RawDocument] = []
        continuation_token: Optional[str] = None

        while len(documents) < max_objects:
            params: dict[str, Any] = {"Bucket": bucket, "Prefix": prefix}
            if continuation_token:
                params["ContinuationToken"] = continuation_token

            response = self.client.list_objects_v2(**params)
            contents = response.get("Contents", []) or []

            for obj in contents:
                if len(documents) >= max_objects:
                    break
                key: str = obj["Key"]
                if key.endswith("/"):
                    continue
                suffix = Path(key).suffix.lower()
                if suffix and suffix not in self.extensions:
                    continue

                get_resp = self.client.get_object(Bucket=bucket, Key=key)
                body = get_resp["Body"].read()
                text = body.decode("utf-8", errors="replace") if isinstance(body, (bytes, bytearray)) else str(body)

                clean_key = key[len(prefix) :].lstrip("/") if prefix and key.startswith(prefix) else key
                doc_id = (
                    clean_key.rsplit(".", 1)[0].replace("/", "__")
                    if "." in Path(clean_key).name
                    else clean_key.replace("/", "__")
                )
                doc_id = doc_id or Path(key).stem or key.replace("/", "__")

                metadata: dict[str, Any] = {
                    "source_type": "s3",
                    "s3_bucket": bucket,
                    "s3_key": key,
                    "etag": str(obj.get("ETag", "")).strip('"'),
                    "tags": list(tags or []),
                }
                if tenant_id:
                    metadata["tenant_id"] = tenant_id
                if isinstance(get_resp.get("Metadata"), dict):
                    metadata.update(get_resp["Metadata"])

                documents.append(
                    RawDocument(
                        doc_id=doc_id,
                        content=text,
                        content_type="auto",
                        filename=Path(key).name,
                        metadata=metadata,
                    )
                )

            if not response.get("IsTruncated"):
                break
            continuation_token = response.get("NextContinuationToken")
            if not continuation_token:
                break

        return documents
