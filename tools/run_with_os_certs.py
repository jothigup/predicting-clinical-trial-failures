#!/usr/bin/env python3
"""Run a pipeline script with TLS certificates checked by the operating system's certificate store.

Needed behind Duke's Zscaler proxy: Python 3.13+ rejects Zscaler's certificate, so the ChEMBL and
regulator downloads fail with CERTIFICATE_VERIFY_FAILED. Verification stays on; it just uses the OS store
(where Zscaler's root is installed) via truststore, which ships inside pip.

    python tools/run_with_os_certs.py scripts/fetch_chembl_api.py --db data/trials.duckdb
"""
import os
import runpy
import sys

from pip._vendor import truststore

truststore.inject_into_ssl()
sys.argv = sys.argv[1:]
if not sys.argv:
    sys.exit(__doc__)
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))   # so the script's own helpers import
runpy.run_path(sys.argv[0], run_name="__main__")
