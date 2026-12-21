# jp-koshikake-kamatsugi

Source note for the catalog (epic 18). Ratios only — no plate images.

- tradition: japanese
- author: Torashichi Sumiyoshi; Gengo Matsui
- title: Wood Joints in Classical Japanese Architecture
- pages: 5-7 (SPLICE 02)
- minThicknessMm: 105
- maxThicknessMm: 200
- minLengthMm: 400

## Ratios

Stepped gooseneck scarf (腰掛け鎌継ぎ). Absolute mm at 105 mm stock (book test drawings): tongue 150, neck 30, head 46, half-depth 52.5, tip 15. Scale linearly with thickness. Book prefers 150–200 mm sections; drawings also show 105 mm.

- tongueLength = thickness * 150 / 105
- neckWidth = thickness * 30 / 105
- headWidth = thickness * 46 / 105
- seatDepth = thickness / 2
- halfDepth = thickness / 2
- tip = thickness * 15 / 105
- midSegment = thickness * 75 / 105
- flareLength = thickness * 60 / 105
- spliceLength = thickness * 150 / 105
- gooseneckRise = thickness * 15 / 105
- leeway = max(0.1, thickness * 0.02)

## Stock roles

- male
- female

## Notes

Seike (*The Art of Japanese Joinery*) names the joint; millimetres below follow Sumiyoshi SPLICE 02 elevation/plan on the 105 mm sample (neck 30, flared head 46, tongue 150 = 15+75+75). Assembly: male drops vertically into the female seat (no axial slide).
