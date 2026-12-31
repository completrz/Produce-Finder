# Produce Finder

Take a photo of a fruit or vegetable and get its name and PLU code. The recognizer runs in the browser: photos are not uploaded, and there is no account or per-scan cost.

The camera screen has a **Live matches** switch. It is off at first, and the choice is remembered on that device. When it is on, the app checks the video about once a second and lists the three closest items under it, with no photo needed. An empty steel scanner looks like a Granny Smith apple to the model, so live mode ignores that answer when nothing in view is green. Other empty surfaces can still bring up a wrong name.

This is a concept for H-E-B cashiers. It is not an official H-E-B app and is not affiliated with or endorsed by H-E-B.

## Use it

- **Computer:** download `produce-finder.html` and open it.
- **Phone:** serve the `docs` folder over HTTPS. On GitHub: Settings, Pages, Deploy from a branch, `main`, `/docs`. Open the address, then add it to the home screen. It works offline after the first load.

## Accuracy

Measured on photos the model did not train on. "Top 5" means the right item was one of the five shown.

| Photos | Count | First choice | Top 3 | Top 5 |
|---|---|---|---|---|
| Everyday photos | 2,674 | 74% | 86% | 90% |
| Opo squash, from a source not used in training | 90 | 84% | 100% | 100% |
| Swedish store photos | 1,668 | 90% | 99% | 99% |
| Store product pictures of less common produce (plain background) | 21 | 90% | 100% | 100% |

The 21 product pictures were not trained on, but versions of the model were compared on them, so that row is optimistic. Six more product pictures (fenugreek, serrano, Anaheim pepper, calabaza, plantain, smooth bitter melon) were used in training, pasted on scanner-like backgrounds, so they cannot be used as a test. Single-item photos and piles score about the same (93% and 95% in the top 3).

The everyday photos include cooked dishes and growing plants, and a photo labelled only "apple" counts as right for any apple. **It has not been tested at a real register**, so do not quote these numbers as checkout accuracy.

The camera covers 159 items. These had very few training photos and are likely to be missed: poblano, jicama, taro, yuca, chayote, kabocha, celery root, lemongrass, horseradish, rutabaga, pattypan, spaghetti squash, arugula, endive, kohlrabi, tamarind, sunchoke, radicchio. Fenugreek was learned from three real photos and one product picture, varied by computer: with one real bunch hidden from training, it came first in 12 of 16 altered copies of that photo, and with another hidden, first in none but in the top five in 15 of 16. It, Anaheim and serrano peppers, calabaza and ridged Chinese okra came from very few photos, so real ones may still be missed. Honeycrisp, Fuji, Envy and Cosmic Crisp apples, malanga and mamey are search only. For Chinese and Indian eggplant, regular bok choy, red and green grapes, Indian bitter melon, fenugreek and sugar cane, the app shows the code from H-E-B's customer-facing product pages in place of the standard one. Search covers 1,081 standard codes.

Honeydew was first learned from photos that turned out to be yellow canary melons. It now uses real honeydew photos, from only a few sources: with the largest source hidden from training, three of its photos in eight altered copies each came first 16 of 24 times and in the top 3 every time. Cantaloupe and honeydew are always listed together. Ataulfo mango (10 test photos, all in the top 3) and bulb onion (3 test photos, in the top 5) are lightly tested. Bulb onion and green onion are easily confused.

White and sweet onion were added from eight photos in all. With its source hidden from training, white onion was in the top 5 for 103 of 108 altered copies. Sweet onion cannot be told from yellow and white onion reliably, so it is always listed right after them.

Boniato was learned from only 8 real photos plus sweet potato photos recoloured to its magenta skin, and tested on 4. Treat it as likely, not proven.

Check codes against the store's own list before using them at a register. Codes customers can see are fine here; do not commit internal ones.

## Rebuild

`src/` holds the page (`template.html`, `app.js`), the item list (`items.py`), the code table (`codes.py`) and the build. `training/` holds the trained model and the pictures shown in the app.

```bash
npm install onnxruntime-web@1.31.1 esbuild @fontsource/barlow @fontsource/barlow-condensed
pip install pillow
python3 src/items.py training/plu.csv
python3 src/build.py training/meta.json training/q.onnx training/pictures training/plu.csv node_modules
python3 src/site.py
```

`training/scripts/` is a record of how the model was trained, not a one-command pipeline: the photo sets have to be downloaded first and the paths adjusted.

## Sources

- Training photos: [Open Images](https://storage.googleapis.com/openimages/web/index.html) (CC BY 2.0), [Grocery Store Dataset](https://github.com/marcusklasson/GroceryStoreDataset) (MIT, Marcus Klasson), [PD12M](https://huggingface.co/datasets/Spawning/PD12M) (public domain), Vegetable Image Dataset by Ahmed, Mamun and Asif (CC BY-SA 4.0; [copy used](https://huggingface.co/datasets/cc92yy3344/vegetable))
- Luffa and round eggplant training photos: [luffa](https://huggingface.co/datasets/Project-AgML/Luffa_quality_classification) and [brinjal](https://huggingface.co/datasets/Project-AgML/BrinjalFruitX_disease_classification) sets by Project-AgML (CC BY 4.0)
- Indian bitter melon, aloe and sugar cane training photos: [vegetables](https://huggingface.co/datasets/Project-AgML/vegetable_classification_bangladesh), [medicinal leaves](https://huggingface.co/datasets/Project-AgML/DIMPSAR_medicinal_leaf_classification) and [cane damage](https://huggingface.co/datasets/Project-AgML/sugarcane_damage_usa) (12 photos, no license stated) by Project-AgML; [cane buds](https://huggingface.co/datasets/InriaXagriscienceFM/multi_view_sugarcane_bud_w_classification) and [cane nodes](https://huggingface.co/datasets/InriaXagriscienceFM/sugarcane_node_and_bud_detection) by InriaXagriscienceFM (the others are CC BY 4.0)
- Ridged Chinese okra training images: cut out from "Ridge gourd - Flügelgurke - Luffa acutangula" on Wikimedia Commons (CC BY 2.0 de)
- Fenugreek training photos (CC BY 2.0): ["Fenugreek"](https://www.flickr.com/photos/98784771@N07/12198061624) by Arizona Herb Association, ["Methi Pulao"](https://www.flickr.com/photos/dkudua/5394973728) by Divya Kudua, ["methi (fenugreek)"](https://www.flickr.com/photos/balusss/17123854441) by balu
- Opo test photos: [bottle gourd dataset](https://huggingface.co/datasets/InriaXagriscienceFM/bottle_gourd_cair_bgd_2025_annotated_for_bott_classification) (CC BY 4.0)
- Pictures in the app: Grocery Store Dataset, PD12M, and Creative Commons photos credited at the bottom of the page. The less common items on a plain white background are H-E-B product photos, which belong to H-E-B and are not covered by any open license
- Base model: EfficientNetV2-S (ImageNet-21k) from [timm](https://github.com/huggingface/pytorch-image-models)
- Runtime: [ONNX Runtime Web](https://github.com/microsoft/onnxruntime), MIT
- Font: Barlow, SIL Open Font License
- Codes: IFPS PLU list, copied from [PLU-Viewer](https://github.com/Offroaders123/PLU-Viewer). Check IFPS terms before commercial use
