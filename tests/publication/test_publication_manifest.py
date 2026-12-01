"""Publication validation rejects mismatched downloads and unsafe archives."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import patch

from research_support.verify_publication import download_dashboard, load_manifest, published_manifests, safe_name, verify_assets


def _write_publication(root: Path, study_id: str) -> tuple[Path, dict]:
    '''
    Writes small synthetic release assets for download checks without network access.
    '''
    directory = root / study_id
    directory.mkdir()
    assets = []
    responses = {}
    for name in ("results", "worlds", "models"):
        bundle = f"{study_id}_{name}"
        stream = BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr(f"{bundle}/data.json", "{}")
        payload = stream.getvalue()
        url = f"https://github.com/example/research/releases/download/v1/{bundle}.zip"
        responses[url] = payload
        assets.append(dict(
            filename=f"{bundle}.zip", bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest(),
            top_level_folder=bundle, download_url=url,
        ))
    manifest = dict(
        schema_version="frozen-study-publication-v1", study_id=study_id,
        repository=dict(url="https://github.com/example/research"), publication=dict(status="published"),
        dashboard=dict(results_bundle=f"{study_id}_results", worlds_bundle=f"{study_id}_worlds"), assets=assets,
    )
    path = directory / "publication_manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path, responses


class PublicationManifestTests(unittest.TestCase):
    def test_relative_paths_reject_traversal_and_host_roots(self):
        for path in ('../x','/x','C:/x','x\\y','x//y','./x','bundle/x.','bundle/x ','bundle/NUL.json','bundle/a?b'):
            with self.subTest(path=path), self.assertRaises(ValueError): safe_name(path)
        self.assertEqual(safe_name('bundle/data.json'),'bundle/data.json')

    def test_archive_hash_top_level_and_contents(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); archive=root/'asset.zip'
            with zipfile.ZipFile(archive,'w') as z: z.writestr('bundle/data.json','{}')
            entry=dict(filename='asset.zip',bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),top_level_folder='bundle')
            self.assertEqual(verify_assets({'assets':[entry]},root)[0]['files'],1)
            with self.assertRaises(ValueError): verify_assets({'assets':[{**entry,'sha256':'0'*64}]},root)
            with self.assertRaises(ValueError): verify_assets({'assets':[{**entry,'top_level_folder':'wrong'}]},root)

    def test_duplicate_manifest_asset_names_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'manifest.json'
            entry=dict(filename='asset.zip',bytes=1,sha256='a'*64,top_level_folder='bundle')
            p.write_text(json.dumps(dict(schema_version='frozen-study-publication-v1',assets=[entry,entry])))
            with self.assertRaises(ValueError):load_manifest(p)

    def test_zip_traversal_is_rejected_even_when_asset_digest_matches(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); p=root/'asset.zip'
            with zipfile.ZipFile(p,'w') as z:z.writestr('bundle/../escape.txt','bad')
            entry=dict(filename=p.name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),top_level_folder='bundle')
            with self.assertRaises(ValueError):verify_assets({'assets':[entry]},root)

    def test_directory_traversal_entry_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); p=root/'asset.zip'
            with zipfile.ZipFile(p,'w') as z:z.writestr('bundle/../escape/','')
            entry=dict(filename=p.name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),top_level_folder='bundle')
            with self.assertRaises(ValueError):verify_assets({'assets':[entry]},root)

    def test_zip_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); p=root/'asset.zip'
            item=zipfile.ZipInfo('bundle/link');item.create_system=3;item.external_attr=0o120777<<16
            with zipfile.ZipFile(p,'w') as z:z.writestr(item,'../../elsewhere')
            entry=dict(filename=p.name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),top_level_folder='bundle')
            with self.assertRaises(ValueError):verify_assets({'assets':[entry]},root)

    def test_manifest_cannot_require_nested_archive_root(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'manifest.json'
            entry=dict(filename='asset.zip',bytes=1,sha256='a'*64,top_level_folder='extra/bundle')
            p.write_text(json.dumps(dict(schema_version='frozen-study-publication-v1',assets=[entry])))
            with self.assertRaises(ValueError):load_manifest(p)

    def test_future_publications_and_optional_worlds_reuse_matching_downloads(self):
        '''
        Discovers added studies and installs only requested dashboard assets without overwriting edits.
        '''
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first, _ = _write_publication(root, "first")
            second, responses = _write_publication(root, "later")
            draft, _ = _write_publication(root, "draft")
            manifest = load_manifest(draft)
            manifest["publication"]["status"] = "draft"
            manifest["assets"][0]["sha256"] = "pending"
            draft.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(published_manifests(root), {"first": first, "later": second})

            destination = root / "downloads"
            with self.assertRaisesRegex(ValueError, "common release directory"):
                download_dashboard(second, " ")
            with patch("research_support.verify_publication.urlopen", side_effect=lambda request, **kwargs: BytesIO(responses[request.full_url])) as request:
                self.assertEqual(download_dashboard(second, destination), destination.resolve())
                self.assertEqual(request.call_count, 1)
                self.assertEqual({path.name for path in destination.iterdir()}, {"later_results"})
                results_file = destination / "later_results" / "data.json"
                original_time = results_file.stat().st_mtime_ns
                download_dashboard(second, destination, include_worlds=True)
                self.assertEqual({path.name for path in destination.iterdir()}, {"later_results", "later_worlds"})
                self.assertEqual(results_file.stat().st_mtime_ns, original_time)
                results_file.write_text("edited", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Existing bundle differs"):
                    download_dashboard(second, destination)
                self.assertEqual(results_file.read_text(), "edited")

    def test_failed_downloads_leave_no_visible_bundle_and_can_be_retried(self):
        '''
        Keeps failed transfers and checksum mismatches out of the loader's results directory.
        '''
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest, responses = _write_publication(root, "study")
            destination = root / "downloads"
            payloads = list(responses.values())
            failures = (
                [BytesIO(payloads[0]), OSError("Interrupted transfer")],
                [BytesIO(payloads[0]), BytesIO(b"x" * len(payloads[1]))],
                [BytesIO(payloads[0] + b"extra")],
            )
            for failure in failures:
                with self.subTest(failure=len(failure)):
                    with patch("research_support.verify_publication.urlopen", side_effect=failure):
                        with self.assertRaises((OSError, ValueError)):
                            download_dashboard(manifest, destination, include_worlds=True)
                    self.assertEqual(list(destination.iterdir()), [])
            with patch("research_support.verify_publication.urlopen", side_effect=lambda request, **kwargs: BytesIO(responses[request.full_url])):
                download_dashboard(manifest, destination, include_worlds=True)
            self.assertEqual({path.name for path in destination.iterdir()}, {"study_results", "study_worlds"})

    def test_case_collisions_are_rejected_before_extraction(self):
        '''
        Rejects archive paths that would overwrite each other on Windows.
        '''
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "asset.zip"
            for names in (("bundle/A.json", "bundle/a.json"), ("bundle/A/x.json", "bundle/a/y.json"), ("bundle/a", "bundle/a/x.json")):
                with self.subTest(names=names):
                    with zipfile.ZipFile(path, "w") as archive:
                        for name in names:
                            archive.writestr(name, "{}")
                    entry = dict(filename=path.name, bytes=path.stat().st_size,
                                 sha256=hashlib.sha256(path.read_bytes()).hexdigest(), top_level_folder="bundle")
                    with self.assertRaisesRegex(ValueError, "Conflicting ZIP paths"):
                        verify_assets({"assets": [entry]}, root)


if __name__=='__main__':unittest.main()
