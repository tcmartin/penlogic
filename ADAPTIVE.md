# Teaching PenLogic and playing games

Run `python -S chat.py` for text or `python chat.py` with NumPy and Pillow for media. For games install `python -m pip install -r requirements-games.txt` and leave off -S.

Try these one at a time in chat.

```text
Use "watermelon", then count vowels, then triple the count
/python [["Ab","BA"],["Cd","DC"],["xy","YX"]]
/shelves [["AB","",""],["A","B",""]]
/chess 7k/5Q2/6K1/8/8/8/8/8 w - - 0 1
/go C3 D3
```

The Python command writes a string transform from examples. The shelves command moves one item at a time from the right end of a shelf. Chess takes a FEN. Go takes a 5×5 move history with A1 at bottom left and Black first.

The audio classifier spoken.npz uses features from the [Free Spoken Digit Dataset by Jakobovski and contributors](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1). The adapted audio parameters are available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Photo features come from the sibling nonneural-vision project and photo.npz was fit on [Imagenette](https://github.com/fastai/imagenette).
