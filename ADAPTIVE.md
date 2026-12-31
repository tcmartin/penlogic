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

## Full-board Go

Use `/go19 Q4 D16 D4` for a 19×19 suggestion after three moves. Letters skip I. Type `/go19` for the opening move. The policy uses liberties, threatened groups, captures, connections, open corners, local influence and positional repetition checks. It has no trained Go parameters. Only the opponent runs a neural network.

To replay the experiment, use the [KataGo 1.19.0 Eigen AVX2 CPU release](https://github.com/lightvector/KataGo/releases/tag/v1.19.0) and the b18 network named in the match log. The runner requires an unused output directory. It saves every move as it happens and writes an SGF after two passes. A move rejected by either rules engine aborts the run. The CPU configuration uses one visit, no pondering, Chinese rules, no handicap, 7.5 komi and no resignation.

```sh
python go19.py /path/to/katago /path/to/kata1-b18c384nbt-s8526915840-d3929217702.bin.gz new-match
python replay19.py new-match --verify
```

The replay check regenerates PenLogic's decisions from board positions without KataGo. The independent area count leaves dead stones on the board. KataGo's final_score may adjudicate them differently.
