# Produce Finder

Take a photo of a fruit or vegetable and get its name and PLU code. The recognizer runs in the browser: photos are not uploaded, and there is no account or per-scan cost.

This is a concept for H-E-B cashiers. It is not an official H-E-B app and is not affiliated with or endorsed by H-E-B.

## Use it

- **Computer:** download `produce-finder.html` and open it.
- **Phone:** serve the `docs` folder over HTTPS. On GitHub: Settings, Pages, Deploy from a branch, `main`, `/docs`. Open the address, then add it to the home screen. It works offline after the first load.

## Accuracy

On 1,704 held-out photos the right item was the first choice 84% of the time and in the top 3 95% of the time. The photos are from Swedish stores, so results on other produce and lighting will differ. The camera knows 49 items. Search covers 1,081 standard codes.

Check codes against the store's own list before using them at a register. Do not commit internal store codes to this public repository.

## Rebuild

`src/` holds the page (`template.html`, `app.js`), the code table (`codes.py`) and the build. `training/` holds the trained model and its scripts.

```bash
npm install onnxruntime-web@1.31.1 esbuild @fontsource/barlow @fontsource/barlow-condensed
pip install pillow
git clone --depth 1 https://github.com/marcusklasson/GroceryStoreDataset
python3 src/build.py training/meta.json training/q.onnx GroceryStoreDataset/dataset training/plu.csv node_modules
python3 src/site.py
```

Retraining also needs `torch`, `torchvision`, `timm`, `onnx`, `onnxscript` and `onnxruntime`. Run `train.py 16`, then `export.py`, from `training/` with `GROCERY_DATASET` set to the dataset folder. The starting weights, saved as `training/mnv3.pth`, are `mobilenetv3_large_100_ra-f55367f5.pth` from the timm releases.

## Sources

- Photos: [Grocery Store Dataset](https://github.com/marcusklasson/GroceryStoreDataset), MIT, Marcus Klasson
- Base model: MobileNetV3 from [timm](https://github.com/huggingface/pytorch-image-models)
- Runtime: [ONNX Runtime Web](https://github.com/microsoft/onnxruntime), MIT
- Font: Barlow, SIL Open Font License
- Codes: IFPS PLU list, copied from [PLU-Viewer](https://github.com/Offroaders123/PLU-Viewer). Check IFPS terms before commercial use
