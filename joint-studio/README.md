# Joint Studio

A standalone, browser-based 3D wood joinery studio for designing, inspecting, validating, and exporting CNC-ready timber joints.

## Getting Started

### Prerequisites

- **Node.js** 20 or newer (`node -v`)
- **npm** (bundled with Node.js)

### Install & Start

```bash
cd /Users/chrber/Documents/projects/tsugite2/tsugite/joint-studio
npm install
npm run dev
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173) in your browser.

### Production Build & Preview

```bash
npm run build
npm run preview
```

### Typecheck & Tests

```bash
npm run typecheck   # TypeScript type check
npm test            # Run the full Vitest suite once
npm run test:watch  # Watch mode for tests
```

## What You Can Do

### 1. Interactive 3D Voxel Joint Editor
- Design interlocking timber joints directly on a 3D height-field grid.
- **Direct manipulation**: hover faces to inspect, click-and-drag in pull mode to extrude or recess voxels, use `←` / `→` to step height cells, and press `Space` to open and close the joint.
- **Parametric setup**: configure voxel resolution, sliding axis, timber count, fixed sides, timber cross-section dimensions, and joint dimensions, or move, rotate, randomise, and clear geometry.
- **Bundled samples**: load sample `.tsu` joints from `public/samples/` (`3_1`, `3_2`, `L_1`, `T_1`, `my_joint`, `test_joint`).

### 2. Real-Time Validity Checks, Overlays & Suggestions
- Live geometric evaluation checks whether a joint can slide together and apart cleanly and flags fragile or breakable regions.
- Toggle colour-coded overlays for contact faces, friction, and validity feedback.
- Apply one-click nearby-edit suggestions to repair invalid joints or improve joint strength.

### 3. Joinery Catalog (European, Japanese, Korean & Voxel)
- Browse **75+ implemented joints** across European (11), Japanese (64), Korean, and Voxel categories with schematics and parametric 3D previews.
- Scrub the **assembly-path slider** or toggle **Open / Close** to inspect how each joint slides apart along its collision-free disassembly path (including perpendicular dovetail lifts, sequential three-way crossings, and pin/key withdrawal).
- Attach and play back local hand-cut reference videos per joint.

### 4. Joint Gallery & Saved Templates
- Browse ranked joint suggestions in the quick picker or open the full **Gallery** grid to compare candidates and apply them directly to the viewport.
- Save, rename, reload, and delete your own **joint templates**.
- Optionally configure external gallery search agents to explore additional voxel configurations.

### 5. Stability Diagnostics & Stress Overlay
- Review geometric stability warnings for the active joint (evaluated using C24 softwood reference stiffness values) and waive or inspect individual issues.
- Toggle the **continuum stress overlay** to visualise utilisation across the timber members.

### 6. Import, Export & CNC Toolpaths
- Import and export `.tsu` joint files and assembly JSON documents.
- Configure milling settings and preview 3D CNC toolpaths directly on the timbers.
- Export CNC G-code ZIP archives for **GRBL**, **Roland**, and **ShopBot** controllers.

### 7. Local Browser Storage & Languages
- Runs entirely in the browser with no desktop shell required. Templates, videos, and workspace data are stored automatically in browser storage (OPFS) or in a local folder you choose via the data directory dialog.
- Switch the interface language between **English**, **German**, and **Russian** from the top-right selector.

## Project Layout

```text
joint-studio/
├── index.html          # Application entry page
├── public/samples/     # Bundled .tsu sample joints
├── src/
│   ├── core/           # Joinery catalog, voxel engine, validity, analysis, CNC exporters
│   ├── references/     # Reference notes for traditional Japanese joints
│   └── *.tsx           # React UI panels and Three.js 3D viewport
└── tests/              # Vitest unit and 3D geometric regression tests
```
