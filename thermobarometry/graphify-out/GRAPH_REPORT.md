# Graph Report - thermobarometry  (2026-12-09)

## Corpus Check
- Corpus is ~9,455 words - fits in a single context window. You may not need a graph.

## Summary
- 52 nodes · 101 edges · 6 communities (3 shown, 3 thin omitted)
- Extraction: 100% EXTRACTED · 0% INFERRED · 0% AMBIGUOUS
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Double keel PTT frames
- Particle tracking from NetCDF
- P-T paths and particle picking
- Double keel layer legend
- Track dataset filtering

## God Nodes (most connected - your core abstractions)
1. `filter_trackdataset()` - 5 edges
2. `classify_particles()` - 4 edges
3. `layers_legend_dk()` - 4 edges
4. `read_track()` - 3 edges
5. `lower_crust_codes()` - 3 edges
6. `plot_ptt()` - 3 edges
7. `plot_PT_field()` - 3 edges
8. `lithology_colors_dk()` - 3 edges
9. `end_of_layers()` - 3 edges
10. `field()` - 2 edges

## Surprising Connections (you probably didn't know these)
- `classify_particles()` --calls--> `numpy`  [EXTRACTED]
  plot_PTT_frames_dk.py →   _Bridges community 0 → community 3_
- `filter_trackdataset()` --calls--> `numpy`  [EXTRACTED]
  plot_PTT_frames_rft2.py →   _Bridges community 5 → community 3_
- `steps_nc_index()` --calls--> `numpy`  [EXTRACTED]
  track_particles_nc_dk.py →   _Bridges community 1 → community 3_

## Import Cycles
- None detected.

## Communities (6 total, 3 thin omitted)

### Community 0 - "Double keel PTT frames"
Cohesion: 0.18
Nodes (4): classify_particles(), lower_crust_codes(), plot_PT_field(), read_track()

### Community 1 - "Particle tracking from NetCDF"
Cohesion: 0.23
Nodes (3): particles_positions(), steps_nc_index(), particles_positions()

### Community 3 - "P-T paths and particle picking"
Cohesion: 0.22
Nodes (6): field(), plot_ptt(), end_of_layers(), take_three_particles(), take_three_particles(), steps_nc_index()

## Knowledge Gaps
- **3 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `filter_trackdataset()` connect `Track dataset filtering` to `Rift PTT plotting scripts`, `P-T paths and particle picking`?**
  _High betweenness centrality (0.078) - this node is a cross-community bridge._
- **Why does `layers_legend_dk()` connect `Double keel layer legend` to `Double keel PTT frames`?**
  _High betweenness centrality (0.078) - this node is a cross-community bridge._