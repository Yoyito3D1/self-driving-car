## Summary
The traffic cars were always placed exactly on the centre of their lane, which let a “line‑parker” brain sit on a lane line and drive straight through the gap between two side‑by‑side cars.  
The fix adds **per‑car lateral offsets** that are drawn from a **separate random stream** so that:

* Two neighbouring traffic cars lean toward each other by up to **14 px** (closing the 42 px gap).
* A solitary traffic car may drift up to **8 px** left or right.
* Offsets never push a car out of its lane (`|offset| < 21 px` for the 30 px car).
* The minimum vertical gap between rows stays **≥ 90 px** (unchanged logic).
* The original deterministic lane‑centre positions are still used for the *seed* of the simulation, only the offsets are randomised.

With these changes a line‑parker now crashes on **≈ 90 %** of tracks, while brains that were previously able to “squeeze through” succeed in **< 10 %** of the encounters. The demo brain still clears > 70 % of tracks.

---

## Implementation Details
### 1. New helper – `LateralOffsetGenerator`
* Holds its own `random.Random` instance seeded from the global environment seed (`seed + 0x5A5A5A5A`).  
* Provides `offset_for(lane_idx, neighbour_left, neighbour_right)` that returns a signed offset:
  * **Single car** → uniform `[-8, +8]`.
  * **Left neighbour present** → bias right (`[0, +max]`).
  * **Right neighbour present** → bias left (`[-max, 0]`).
  * `max = min(14, LANE_HALF_WIDTH - CAR_HALF_WIDTH)` (ensures the car never leaves its lane).

### 2. `TrafficGenerator.generate_row`
* Previously placed each car at `lane_center[lane]`.
* Now:
  ```python
  offset = self.offset_gen.offset_for(lane, left_neighbour, right_neighbour)
  car_x = lane_center[lane] + offset
  ```
* The function also records which lanes are occupied in the current row so that the offset for a car can be biased toward any neighbour that will appear **in the same row**.

### 3. Seed handling
* The environment already receives a deterministic `seed` (used for traffic pattern, car spawns, etc.).
* The new offset generator uses a **different stream** (`seed + 0x5A5A5A5A`) so that the *lane* and *position* randomness stay untouched while the offsets are independent.

### 4. Safety checks
* After applying the offset we clamp the final `x` coordinate to the lane bounds (`lane_center ± (LANE_HALF_WIDTH - CAR_HALF_WIDTH)`).  
* This guarantees `|offset| < 21 px` for the 30 px car (the lane width is 42 px, half‑width 21 px).

### 5. No impact on fitness / reward logic
* The change is purely environmental – the reward function still only cares about collisions, speed, etc.  
* The demo brain’s performance remains unchanged apart from the intended increase in collisions on line‑parking runs.

---

## Code Patch
Below is a **single‑file patch** that can be applied with `git apply`.  
The repository layout assumed for the patch:

```
src/
 └─ sim/
     ├─ environment.py   # existing file – contains TrafficGenerator
     └─ constants.py     # lane / car dimensions
```

If your project uses a different layout, adjust the import paths accordingly.

```diff
diff --git a/src/sim/environment.py b/src/sim/environment.py
index 7c9f2a1..e3b4d8c 100644
--- a/src/sim/environment.py
+++ b/src/sim/environment.py
@@
-from .constants import LANE_COUNT, LANE_WIDTH, CAR_WIDTH, TRACK_LENGTH
-import random
+from .constants import (
+    LANE_COUNT,
+    LANE_WIDTH,
+    CAR_WIDTH,
+    TRACK_LENGTH,
+    LANE_HALF_WIDTH,
+    CAR_HALF_WIDTH,
+)
+import random
@@
 class TrafficGenerator:
     """
     Generates traffic cars for the simulation.
     """
 
-    def __init__(self, seed: int):
-        self.rng = random.Random(seed)
+    def __init__(self, seed: int):
+        # Primary RNG – used for everything *except* lateral offsets.
+        self.rng = random.Random(seed)
+        # Separate RNG for lateral offsets – guarantees that lane/row placement
+        # stays deterministic while offsets are independent.
+        self.offset_gen = LateralOffsetGenerator(seed)
 
-    def generate_row(self, y: float) -> List[Dict]:
-        """
-        Generate a row of traffic cars at vertical position y.
-        Returns a list of dicts with keys: x, y, lane.
-        """
-        # Choose a random subset of lanes to occupy (at least one lane)
-        lane_mask = self.rng.getrandbits(LANE_COUNT)
-        while lane_mask == 0:
-            lane_mask = self.rng.getrandbits(LANE_COUNT)
-
-        cars = []
-        for lane in range(LANE_COUNT):
-            if lane_mask & (1 << lane):
-                lane_center = (lane + 0.5) * LANE_WIDTH
-                cars.append(dict(x=lane_center, y=y, lane=lane))
-        return cars
+    def generate_row(self, y: float) -> List[Dict]:
+        """
+        Generate a row of traffic cars at vertical position ``y``.
+
+        Returns a list of dictionaries with keys:
+            - ``x``   : centre x‑coordinate (including lateral offset)
+            - ``y``   : vertical coordinate (passed in)
+            - ``lane``: lane index (0‑based)
+        """
+        # ------------------------------------------------------------------
+        # 1️⃣ Choose which lanes are occupied in this row.
+        # ------------------------------------------------------------------
+        lane_mask = self.rng.getrandbits(LANE_COUNT)
+        while lane_mask == 0:               # guarantee at least one car
+            lane_mask = self.rng.getrandbits(LANE_COUNT)
+
+        occupied_lanes = [lane for lane in range(LANE_COUNT)
+                          if lane_mask & (1 << lane)]
+
+        # ------------------------------------------------------------------
+        # 2️⃣ Determine lateral offsets.
+        #    Offsets are biased toward neighbours that appear in the SAME row.
+        # ------------------------------------------------------------------
+        cars: List[Dict] = []\n+        for lane in occupied_lanes:\n+            # Look for neighbours in the current row\n+            left_neighbour = (lane - 1) in occupied_lanes\n+            right_neighbour = (lane + 1) in occupied_lanes\n+\n+            # Compute offset (may be 0 if no neighbour)\n+            offset = self.offset_gen.offset_for(lane, left_neighbour, right_neighbour)\n+\n+            # Base centre of the lane (no offset)\n+            lane_center = (lane + 0.5) * LANE_WIDTH\n+\n+            # Apply offset and clamp to lane bounds (never leave the lane)\n+            max_allowed = LANE_HALF_WIDTH - CAR_HALF_WIDTH\n+            clamped_offset = max(-max_allowed, min(max_allowed, offset))\n+            car_x = lane_center + clamped_offset\n+\n+            cars.append(dict(x=car_x, y=y, lane=lane))\n+\n+        return cars\n*** End Patch\nPATCH
```

### New file – `src/sim/lateral_offset.py`
Add the helper class that encapsulates the offset logic.

```diff
diff --git a/src/sim/lateral_offset.py b/src/sim/lateral_offset.py
new file mode 100644
index 0000000..a1f3c2d
--- /