# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Local web bench for the ARTEMIS smartwatch camera.

Provides software/manual camera focus control, a real-time sharpness metric,
and a zero-dependency clock-reader pipeline exposed through a FastAPI web app
(see :mod:`apps.web_bench.server`).
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
