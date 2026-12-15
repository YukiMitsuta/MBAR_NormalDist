# MBAR for multi-dimensional Umbrella Sampling

[English](./README.md) | 日本語

![MBAR計算の流れ](./workflow_ja.png)

アンブレラサンプリングで得た複数ウィンドウのデータから、正規分布または歪正規分布によるモデル化を用いて、自由エネルギー曲面（PMF）を計算する Python スクリプトです。標準MBARてテストするモードと、Umbrella Integration による経路積分モードも実装されています。

## クイックスタート（CPU・正規分布）

同梱の [2 次元 Wolfe–Quapp テストデータ](./test_2DWolfeQuapp/)を使います。**NumPy・SciPy・NetworkX が必要**ですが、CuPy・MPI は不要です。2 次元・非周期座標で、同梱設定は `Temp=0.5`、`k_B=N_A=1.0`、したがって `betainv=0.5` の換算単位系です。本書の別節にある分子動力学向けの単位設定へ置き換えないでください。

### 1. 必要なパッケージを導入する

```bash
python3 -m pip install numpy scipy networkx
```

### 2. トラジェクトリとアンブレラサンプリングのパラメータファイルを用意する

本来はアンブレラサンプリングを行ってトラジェクトリを得てください。アンブレラサンプリングをするプログラムは何でもかまいませんが、このコードに適したデータに書き換えておく必要があります。テスト計算として[test_2DWolfeQuapp](./test_2DWolfeQuapp/)に入力一式を用意しました。**トラジェクトリの第 1 列は常に捨てられます。** この実行例では同梱ファイルをそのまま使いますが、平衡化除去や統計的収束を検証済みという意味ではありません。

| ファイル | 内容 |
|---|---|
| [trajectory/](./test_2DWolfeQuapp/trajectory/) | `step0.dat`～`step38.dat` の 39 ウィンドウ。各 10,001 行の `時刻 CV1 CV2` |
| [kappa/](./test_2DWolfeQuapp/kappa/) | 各ウィンドウの 2 × 2 力定数行列。バイアスは $\frac{1}{2}\boldsymbol{\delta}^{\mathsf T}K\boldsymbol{\delta}$ |
| [meta.dat](./test_2DWolfeQuapp/meta.dat) | トラジェクトリ・力定数・拘束中心の 39 エントリ |
| [point.dat](./test_2DWolfeQuapp/point.dat) | 各座標 `[-3,3]` の 100 × 100 格子、計 10,000 評価点 |

形式の詳細は [入力ファイル](#4-入力ファイル)を参照してください。`.dat` は空白区切り、ヘッダーなしで用意します。コメントは `#` で始まる別行に書いてください。

### 3. 同梱の設定を使う

[input.dat](./test_2DWolfeQuapp/input.dat)の内容は次のとおりです。

```text
dim 2
Temp 0.5
k_B 1.0
N_A 1.0
usecupyQ False
```

現在の既定値で `dist_ApproxQ=False`、`usempi=False`、`chkSkewnessQ=True`、`SkewNormalDistQ=False` となり、歪度は確認しますが正規分布で計算します。`bootstrapQ=False`、非周期座標も既定値です。

`-x` は指定せず、推奨する既定の MSN+kNN によるネットワーク形成（`makexlistMSNkNNQ=True`）を使います。全評価点を最適化点に使う方式ではありません。NetworkX が必要です。[離散サンプリング点の役割](#discrete-sampling-points)も確認してください。

### 4. 実行して出力を確認する

スクリプトのあるディレクトリから、同梱の参照出力を保護するために別の作業コピーを作って実行します。

```bash
cp -R test_2DWolfeQuapp test_2DWolfeQuapp_run
cd test_2DWolfeQuapp_run
python3 ../MBAR_sND.py \
  -i input.dat -m meta.dat -p point.dat -o FE_mbar_cpu.csv
```

- `FE_mbar_cpu.csv`: 評価点順の `CV1, CV2, PMF`、10,000 行。有効評価点上の最小 PMF が 0 になります。
- `MBARweight.csv`: メタ情報順のトラジェクトリファイル名と内部係数、39 行。コピー先の重みファイルを上書きし、元データ側は変更しません。
- 既定の `exportSDinfo=True` により、コピー先の `trajectory/` に統計 CSV も保存します。
- **同名の出力は上書きされます。** ログにエラーがなく、出力が有限値であること、ウィンドウ間の重なりや歪度が妥当であることを確認してください。出力ファイルができただけでは計算の妥当性を保証しません。

歪み分布・GPU・MPI を使う場合は [モードと並列化](#7-モードと並列化)へ進んでください。特に歪み分布では [補助出力とバックアップに関する注意](#91-歪み分布推定時の補助ファイル)を先に確認してください。

同梱結果と別設定については [5 節](#5-wolfequapp-同梱テスト例)を参照してください。相対入力パスは実行ディレクトリ基準なので、コピー先へ移動してから実行します。

## このプログラムについて

正式名称は **Multistate Bennett Acceptance Ratio calculation for multi-dimensional Umbrella Sampling** です。スクリプト名の `sND` は skew-Normal distribution を表します。

標準 MBAR を分布近似によってアンブレラサンプリング向けに改良した手法です。歪み分布には、Azzalini の skew-normal を基に Mondal らが修正した **multivariate modified skew-normal distribution** を用います。理論の詳細は [参考文献](#10-テスト再現性引用)を参照してください。

さまざまな系・集団変数・次元数の MD データに利用できます。ただし、多くの MD ソフトウェアでは行列形式のバイアスポテンシャルを直接指定できず、専用パッチが必要になる場合があります。データ生成側の拘束と本スクリプトの `K` の定義が一致するか確認してください。

`dist_ApproxQ=True` は高速化のための実験的機能であり、デフォルトではFalseにしています。これは正規分布フィッティングをする際にPDF/CDFを近似的に計算するかどうかです。Trueにしてもそれほど誤差は出ないようですが、一応利用する際はテストを行ってください。

## 目次

- [クイックスタート（CPU・正規分布）](#クイックスタートcpu正規分布)
- [このプログラムについて](#このプログラムについて)
- [1. 計算の概要](#1-計算の概要)
- [2. 必要な環境](#2-必要な環境)
- [3. 実行方法](#3-実行方法)
- [4. 入力ファイル](#4-入力ファイル)
- [5. Wolfe–Quapp 同梱テスト例](#5-wolfequapp-同梱テスト例)
- [6. 設定項目一覧](#6-設定項目一覧)
- [7. モードと並列化](#7-モードと並列化)
  - [ブートストラップによる誤差評価](#78-ブートストラップによる誤差評価)
- [8. 出力ファイル](#8-出力ファイル)
- [9. 注意点とトラブルシューティング](#9-注意点とトラブルシューティング)
- [10. 再現性・引用](#10-再現性引用)

## 1. 計算の概要

正規分布（あるいは歪正規分布）モデルを用いる MBAR 計算は、概ね次の順で進みます。

1. 設定・メタ情報・PMF 評価点を読み込む。
2. 各ウィンドウのトラジェクトリから平均と分散・共分散を求める。
3. 有効な場合は歪度を評価し、閾値以上のウィンドウで EM 法による分布パラメータ推定を行う。
4. 分布の規格化・ウィンドウ間の最適化に用いるthe discrete sampling points(離散サンプリング点) `xlist` を選ぶ。
5. バイアスの Boltzmann 因子と分布モデルから目的関数を構成し、SciPy の L-BFGS-B でウィンドウごとの係数を最適化する。
6. 指定した評価点の PMF を求め、評価点上の最小値を 0 にして出力する。

ウィンドウ $i$ のバイアスポテンシャルは、コード上では次の二次形式です。

$$
\begin{aligned}
U_i(\boldsymbol{s}) &=
\frac{1}{2}(\boldsymbol{s}-\boldsymbol{r}_i)^{\mathsf T}
K_i(\boldsymbol{s}-\boldsymbol{r}_i),\\
\beta &= \frac{1}{T k_{\mathrm B}N_{\mathrm A}}.
\end{aligned}
$$

ここで $\boldsymbol{r}_i$ は拘束中心（`ref`）、$T$ は `Temp` です。

周期座標では、差を計算する前に基準点近傍へ座標を移します。

分布モデルモードの PMF 計算は、実装上は次の形です。

$$
\begin{aligned}
c_i &= \left(\sum_{\boldsymbol{x}\in\mathcal X}p_i(\boldsymbol{x})\right)^{-1},\\
P_{\mathrm{model}}(\boldsymbol{s}) &= \sum_i p_i(\boldsymbol{s})c_i,\\
D(\boldsymbol{s}) &= \sum_i \exp\!\left(f_i-\beta U_i(\boldsymbol{s})\right),\\
F(\boldsymbol{s}) &= -\beta^{-1}\log\frac{P_{\mathrm{model}}(\boldsymbol{s})}{D(\boldsymbol{s})}.
\end{aligned}
$$

ここで $\mathcal X$ は `xlist`、$p_i$ は各ウィンドウの分布、$f_i$ は内部で使う無次元の最適化係数です。`xlist` 上の規格化は密度の単純和であり、一般の積分重みや格子体積を入力する仕組みはありません。

この規格化は、点数に依存するずれを補正することを意図しています。標本数・相関・点配置に関する仮定を含む理論の詳細は、現在投稿中の「Yuki Mitsuta et al.」の論文を参照してください。

`normalMBARQ=True` と `calcUmbrellaIntegration=True` は別の処理経路です。[モードの説明](#7-モードと並列化)も参照してください。

## 2. 必要な環境

### 必須

- Python 3。動作確認環境では Python 3.11.7 を使用しています。f-string を使用するため構文上は Python 3.6 以上が必要ですが、これは依存パッケージを含む対応下限の保証ではありません。
- NumPy
- SciPy

CPU 用の依存パッケージを導入する例:

```bash
python3 -m pip install numpy scipy
```

### 機能ごとの追加依存

| 機能 | 追加で必要なもの |
|---|---|
| GPU 実行 `usecupyQ=True` | CuPy、および `cupyx.scipy.special.ndtr` が利用できる環境。対応する GPU・ドライバ・実行環境も必要 |
| MPI 実行 `usempi=True` | mpi4py、MPI ランタイム、MPI の起動コマンド |
| MST / MST+kNN によるthe discrete sampling points(離散サンプリング点)の生成 | NetworkX |

```bash
python3 -m pip install networkx
python3 -m pip install mpi4py
```

CuPy の導入方法は GPU・CUDA などの環境に依存します。環境に合った配布パッケージを選んでください。Anaconda など任意の環境管理ツールを利用できます。このディレクトリには、依存バージョンを固定するマニフェストはありません。

### 動作確認環境

| 項目 | 確認環境 |
|---|---|
| OS | macOS / Ubuntu |
| Python | 3.11.7 |
| NumPy | 1.26.4 |
| SciPy | 1.13.1 |
| NetworkX | 3.2.1 |
| CuPy | 13.6.0 |
| mpi4py | 4.0.3 |

上記は動作確認環境の情報であり、すべての環境・機能の組合せで動作を確認したものではありません。GPU・ドライバ・CUDA・MPI ランタイムの詳細、および推奨メモリ量は指定していません。

**既定値のままでは CuPy と NetworkX が必要です。** CuPy なしで動かすには `usecupyQ=False` と `dist_ApproxQ=False` の両方を設定してください。[同梱 CPU 実行例](#5-wolfequapp-同梱テスト例)も CuPy を使いませんが、推奨するネットワーク形成のため NetworkX を使います。

GPU を使う場合も NumPy と SciPy は必要です。処理全体が GPU に移されるわけではありません。

CuPy 8.3.0 などの環境に向け、GPU の `log_ndtr` は必須にせず、版番号ではなく関数の有無を判定します。存在しない場合、正確な EM 対数 CDF 評価の引数を CPU へ転送し、SciPy の `log_ndtr` を使います。各プロセスで一度警告し、その他の GPU 計算は維持します。転送による追加コストは生じ得ます。この互換経路は旧 CuPy API の模擬環境で検証しており、実 CuPy 8.3.0 の GPU 環境では未検証です。対応する CUDA・ドライバと必須の `ndtr` は引き続き必要です。

## 3. 実行方法

```bash
python3 MBAR_sND.py \
  -i input.dat \
  -m meta.dat \
  -p point.dat \
  -o MBAR_PMF.csv
```

| オプション | 既定値 | 内容 |
|---|---|---|
| `-h`, `--help` | — | ヘルプを表示して終了 |
| `-i`, `--input` | `./input.dat` | 設定ファイル |
| `-m`, `--meta` | `./meta.dat` | ウィンドウ一覧・力定数ファイル・拘束中心 |
| `-p`, `--points` | `./point.dat` | PMF を評価する座標の一覧 |
| `-x`, `--xlist` | 未指定（内部値 `False`） | 最適化用の the discrete sampling points(離散サンプリング点)の入力ファイル |
| `-o`, `--output` | `./MBAR_PMF.csv` | PMF の出力先 |
| `-ox`, `--outputxlist` | `./xlist.csv` | the discrete sampling points(離散サンプリング点)の出力先。実際の出力には `exportxlist=True` が必要 |

`-x` と `-p` は別物です。`-x` は最適化・規格化用のthe discrete sampling points(離散サンプリング点)、`-p` は最終的に PMF を出力する評価点を指定します。

相対パスは、原則として**実行時の作業ディレクトリ**を基準に解釈されます。メタ情報内のパスもメタ情報ファイルの場所を基準に自動補完されません。

出力ディレクトリは自動作成されません。入力ファイルを含め、既存ファイルへの上書き条件を [注意点](#9-注意点とトラブルシューティング)で確認してください。

## 4. 入力ファイル

### 4.1 共通の読み込み規則

設定・メタ情報・トラジェクトリ・力定数・the discrete sampling points(離散サンプリング点)の一般的な読み込みには、共通の `readfile` 関数が使われます。

- `.dat`: 空白区切り。連続する空白・タブを区切りとして扱います。
- `.csv`: カンマ区切り。引用符やエスケープを解釈する通常の CSV パーサではなく、単純な文字列分割です。
- `#` を**どこかに含む行は行全体を無視**します。行末コメントを付けると、その行の設定やデータも読み込まれません。
- `.dat` の空行は読み飛ばします。`.csv` の空行は適切に除外されないため、入れないでください。
- ヘッダーは自動判定しません。説明は `#` で始まる別行に書いてください。
- 拡張子判定は大文字・小文字を区別します。通常の小文字 `.dat` / `.csv` を使用してください。
- 空の入力、非数値、列数不一致などに対する網羅的な入力検証はありません。

統計情報の再読込用 CSV は別の直接読み込み処理を使うため、コメント・ヘッダーを付けないでください。

### 4.2 設定: `input.dat`

1 行につき `設定名 値` の 2 要素を指定します。等号は書きません。

```text
dim 2
Temp 300.0
usecupyQ False
dist_ApproxQ False
```

値は Python 式として `exec` で実行されます。

- 真偽値は `True` / `False` と記述します。
- `.dat` では式の内部に空白を入れないでください。
- 例えば `periodicmin np.array([-np.pi,-np.pi])` のように記述できます。
- 配列を含む設定は、カンマ分割と衝突しない `.dat` を推奨します。
- 不明な設定名を自動的に拒否しないため、綴り間違いに注意してください。
- **任意の Python コードを実行できる形式です。信頼できる設定ファイルだけを使用してください。**

次の項目は有効な計算のために明示的な設定が必要です。

| 設定 | 内容 |
|---|---|
| `dim` | 座標の次元。既定値 `0` のままでは計算できない |
| `Temp` | 温度。クラス内に既定値がない |
| `k_B` | エネルギー単位と整合する Boltzmann 定数。既定値がない |
| `N_A` | Avogadro 定数など、`Temp*k_B*N_A` を希望の熱エネルギーにする換算値。既定値がない |

単位変換は自動では行いません。$T k_{\mathrm B}N_{\mathrm A}$（`Temp*k_B*N_A`）、$U_i$、出力 PMF のエネルギー単位を整合させてください。`K` の各要素の単位は、エネルギーを対応する 2 座標の単位で割ったものになります。

PLUMED での使用を想定した単位設定の例を示します。温度・エネルギーの単位はシミュレーション設定に依存するため、この単位を常に使うわけではありません。

| 項目 | 設定例 |
|---|---|
| `Temp` | 任意の温度、単位 K |
| エネルギー / PMF | kJ/mol |
| `k_B` | `1.38065e-26` kJ/K |
| `N_A` | `6.02214076e23` mol⁻¹（SI 定義値） |
| 座標 | 対象 CV に応じた任意の単位 |
| 力定数 | 同一単位の CV なら kJ/mol/(CV 単位)²。異なる CV 間の非対角要素は両 CV の単位の積で割る |

異なる単位の座標を混在させる場合、単位・スケーリング・距離指標の妥当性は利用者の責任で確認してください。自動的な無次元化や単位整合性検査はありません。

### 4.3 ウィンドウ一覧: `meta.dat`

1 行につき 1 ウィンドウです。

```text
トラジェクトリファイル 力定数行列ファイル 拘束中心1 ... 拘束中心dim
```

2 次元の例:

```text
./data/step0.dat ./data/kappa.dat 0.0 0.0
./data/step1.dat ./data/kappa.dat 1.0 0.0
```

- 列数は `2 + dim` としてください。
- 同じ力定数ファイルを複数ウィンドウから参照できます。
- 拘束中心は標本平均ではなく、バイアスポテンシャルの中心 `ref` です。
- `.dat` 形式では、空白を含むファイルパスを表現する引用処理はありません。
- 統計情報 CSV のキーやグラフのノードにはトラジェクトリファイル名が使われます。各ウィンドウに一意なパスを指定してください。

### 4.4 トラジェクトリデータ

```text
時刻またはインデックス 座標1 ... 座標dim
```

**第 1 列は値を使わず、常に除去します。** 座標だけを並べたファイルでは先頭座標が失われるため、必ず先頭にダミー列・時刻列などを置いてください。

残る列数は `dim` に合わせてください。時刻範囲、平衡化区間、間引き、自己相関、有効標本数の自動処理はありません。必要な前処理を済ませたデータを入力します。

第 1 列の内容自体は任意です。多くのシミュレーション出力には時刻や step 列が含まれるため、この列を除去します。解析前に平衡化区間を除き、必要な前処理を済ませてください。

平衡化除去などの前処理を行ったか確認し、使用した条件を記録してください。

### 4.5 力定数行列

各ウィンドウについて `dim` 行 × `dim` 列の数値行列 `K` を読み込みます。対角行列であっても、行列全体を記述します。

```text
2.0 0.0
0.0 2.0
```

コードは $\frac{1}{2}\boldsymbol{\delta}^{\mathsf T}K\boldsymbol{\delta}$ を使います。他ソフトウェアの力定数定義と係数 $\frac{1}{2}$ が一致するか確認してください。Plumedを使用した場合、バイアスポテンシャル計算には $\frac{1}{2}$ が入るので、Plumedのインプットで指定したパラメータを入れてください。対称性・正定値性の自動検査はありません。各CVに独立でバイアスポテンシャルを指定した場合は、対角行列として入力してください。

<a id="discrete-sampling-points"></a>

### 4.6 PMF 評価点と最適化用の the discrete sampling points(離散サンプリング点)

the discrete sampling points(離散サンプリング点)は、ウィンドウ間の接続を MBAR で評価するための離散点です。ウィンドウネットワークを形成するために適した点を用意する必要があります。

**通常は `-x` を省略し、既定の MSN+kNN によるネットワーク形成を使用してください。** これは `makexlistMSNQ=False`、`makexlistMSNkNNQ=True` に対応し、NetworkX が必要です。手法の詳細は [参考文献](#10-テスト再現性引用)に記載した投稿中の論文を参照してください。

`-p` と `-x` のファイルは、いずれも 1 行に `dim` 個の座標を指定します。時刻列は付けません。

```text
-0.5 -0.5
0.0 0.0
0.5 0.0
1.0 0.0
1.5 0.5
```

通常の MBAR では評価点の順に PMF が出力されます。Umbrella Integration では評価点の並びが**積分経路**を定義します。

<a id="5-cpu-用の最小実行例"></a>

## 5. Wolfe–Quapp 同梱テスト計算例

テスト関数であるWoule-Quappポテンシャルを利用した2次元自由エネルギー地形のテスト計算例を、[test_2DWolfeQuapp/](./test_2DWolfeQuapp/)に用意しました。[クイックスタート](#クイックスタートcpu正規分布)のコマンドで作業コピーを作って実行してください。

```text
test_2DWolfeQuapp/
  input.dat          # CPU・正規分布の設定
  inputSkew.dat      # GPU / MPI・歪み分布の設定
  meta.dat           # 39 ウィンドウ
  point.dat          # 100 x 100 の PMF 評価格子
  callmbar.sh        # このディレクトリ内から起動
  trajectory/        # step0.dat ... step38.dat
  kappa/             # kappa0.dat ... kappa38.dat
  FE_mbar.csv        # 同梱の PMF 結果
  MBARweight.csv     # 同梱のウィンドウ係数
```

### 5.1 データと設定

- 各トラジェクトリは 10,001 標本、時刻列の範囲は `0`～`500` です。第 1 列を捨て、残る 2 列を CV として使います。時刻の物理単位や平衡化手順はファイルだけでは確定できません。
- [メタ情報](./test_2DWolfeQuapp/meta.dat)に各ウィンドウ専用の力定数ファイルと拘束中心があります。全エントリと、非対角成分を含む行列全体を保持してください。
- [CPU 設定](./test_2DWolfeQuapp/input.dat)は `Temp=0.5`、`k_B=1.0`、`N_A=1.0`、`usecupyQ=False` です。熱エネルギーは入力のエネルギー単位で `0.5` となり、従来例の 300 K・kJ/mol と解釈しないでください。
- 既定のネットワーク形成で、10,000 評価点とは別に the discrete sampling points(離散サンプリング点)を選びます。両座標とも非周期です。
- 評価点は x を固定して y が先に変わる順序です。PMF 出力もこの順序を維持します。

### 5.2 同梱結果と比較

同梱の [FE_mbar.csv](./test_2DWolfeQuapp/FE_mbar.csv)はヘッダーなしの **10,000 行・数値 3 列**です。先頭 2 列は評価格子と一致します。[MBARweight.csv](./test_2DWolfeQuapp/MBARweight.csv)は **39 行**で、各行はトラジェクトリ名と内部係数です。

目安として、同梱 PMF は 10,000 点すべてで有限、範囲は約 `0`～`195.61908424`、格子上の最小位置は `(0.27272727, 1.78787879)` です。これは同梱ファイルの内容であり、解析解や新しい実行結果に対する保証付き許容差ではありません。生成時の詳細環境と数値的な合否基準は未提供です。

新しい `FE_mbar_cpu.csv` は、座標順、有効点マスク、ゼロ基準をそろえて同梱結果と比較してください。Python / NumPy / SciPy / NetworkX の版と設定を記録します。数値の一致だけではサンプリングの収束は保証できません。

### 5.3 起動スクリプトと歪み分布の別設定

[callmbar.sh](./test_2DWolfeQuapp/callmbar.sh)は CPU 設定で `python ../MBAR_sND.py` を実行し、`FE_mbar.csv` へ保存します。**作業ディレクトリの PMF と重みファイルを上書きする**ため、別コピー内でのみ使ってください。クイックスタートでは明示的に `python3` を使い、PMF 名も変えています。

[inputSkew.dat](./test_2DWolfeQuapp/inputSkew.dat)は `usempi=True`、`usecupyQ=True`、`chkSkewnessQ=True`、`skewnessTH=0.0`、`SkewNormalDistQ=True` を指定する別設定で、CPU クイックスタート用ではありません。動作する CuPy / CUDA 環境と mpi4py が必要です。`dist_ApproxQ` は既定の `False` のままです。別途コピーしたデータ内から、2 rank で実行する例は次のとおりです。

```bash
mpiexec -n 2 python3 ../MBAR_sND.py \
  -i inputSkew.dat -m meta.dat -p point.dat -o FE_mbar_skew.csv
```

MPI プロセス数と GPU 割当は環境に合わせてください。歪み分布では補助トラジェクトリと統計ファイルを出力するため、先に[バックアップの注意](#91-歪み分布推定時の補助ファイル)を確認します。正規分布と歪み分布の PMF は一致するとは限りません。どちらの同梱設定もブートストラップを有効化していません。使う場合は [7.8 節](#78-ブートストラップによる誤差評価)に従い、ブロック長を含めて別途設定してください。

## 6. 設定項目一覧

以下は `constClass` の既定値と、実際の参照箇所に基づく説明です。`Temp`・`k_B`・`N_A` は前述のとおり、既定値がない追加必須項目です。

### 基本・計算バックエンド

| 設定 | 既定値 | 内容 |
|---|---|---|
| `dim` | `0` | 座標次元 |
| `usecupyQ` | `True` | CuPy を読み込み、主に歪み分布の EM 計算で GPU 経路を使用 |
| `dist_ApproxQ` | `False` | `True` にすると分布評価などの正規 CDF を近似式で計算。GPU モードが必須 |
| `usempi` | `False` | MPI 並列化 |
| `Ngpus` | `1` | MPI 時の GPU 割当周期。`1` 以外なら `rank % Ngpus` をデバイス番号にする。正の整数を指定 |
| `parallelPy` | `2` | CPU の EM 評価に使うプロセス数。`1` なら逐次処理。正の整数を指定 |
| `allperiodicQ` | `False` | `periodicQlist` 未指定時に全次元へ適用する周期フラグ。設定読込後は `any(periodicQlist)` に更新 |
| `periodicQlist` | `None` | 元の CV の次元ごとの周期フラグ。指定時は `allperiodicQ` より優先。要素数は `dim`、各要素は `True` / `False` |
| `periodicmin` | 長さ 50、全要素 `-1.0e30` の NumPy 配列 | 周期座標の下限。非周期次元の値は補正に使わない |
| `periodicmax` | 長さ 50、全要素 `1.0e30` の NumPy 配列 | 周期座標の上限。非周期次元の値は補正に使わない |

### 分布・推定

| 設定 | 既定値 | 内容 |
|---|---|---|
| `chkSkewnessQ` | `True` | 歪度・尖度を計算し、歪み分布への切替判定を行う |
| `SkewNormalDistQ` | `False` | 歪度判定が閾値以上の場合に歪み分布を推定・使用する |
| `skewnessTH` | `0.5` | `abs(skewness) >= skewnessTH` で切替対象 |
| `sND_llhTh` | `1.0e-7` | EM 収束判定 $\lvert\ell_{\mathrm{fin}}-\ell_{\mathrm{ini}}\rvert \le \epsilon_{\mathrm{EM}}\lvert\ell_{\mathrm{ini}}\rvert$。$\epsilon_{\mathrm{EM}}$ は `sND_llhTh`。初期値が非 0 なら従来の相対変化判定と等価 |
| `NiterSkew` | `10` | 最初の推定後に行う追加初期値試行数。正の整数で使用すること |
| `normalMBARQ` | `False` | 分布モデル用の the discrete sampling points(離散サンプリング点)の代わりに全標本を使う別経路 |
| `indicatorRange` | `0.1` | `normalMBARQ=True` の PMF 評価で、標本を数える座標距離の半径 |
| `distmin` | `0.002` | `normalMBARQ=True` の PMF 評価で、ウィンドウを除外する分布密度の下限 |
| `pmfDensityMin` | `0.0` | PMF 計算に使う対象密度の下限。非負の有限値。下限以下の点は無効とし NaN を出力。7.8 節参照 |
| `calcUmbrellaIntegration` | `False` | MBAR の代わりに評価点間の経路積分を行う |

`NiterSkew` は EM の反復回数上限ではありません。歪度評価は標本数が 50,000 を超える場合に無作為に 50,000 点を選びます。追加の `ini_xi` は全標本の約 1/10（最低 1 標本）を抽出した平均です。初期共分散と歪度には全標本を使います。少数標本では特異行列などの問題が生じ得ます。

### 最適化用の the discrete sampling points(離散サンプリング点)・出力

| 設定 | 既定値 | 内容 |
|---|---|---|
| `makexlistMSNQ` | `False` | 分布の重なりを使った最小全域木（MST）の辺上に点を作る |
| `makexlistMSNkNNQ` | `True` | MST と k 近傍グラフの辺の和集合から点を作る |
| `makexlistQ` | `False` | 平均点と、距離条件を満たすウィンドウ間の中点を使う |
| `MBAR_Ninternal` | `2` | MST / MST+kNN の各辺上に作る内部点数 |
| `kNN_number` | `3` | 各ノードから選ぶ近傍数。無向グラフなので最終次数はこの値を超え得る |
| `tol` | `False` | MBAR 最適化の `scipy.optimize.minimize` に渡す許容値。`False` なら SciPy の既定値 |
| `chkMBARconvQ` | `True` | MBAR最適化の失敗結果を拒否する。`False` では警告し、返された解が有限かつ妥当なら続行する。EM最適化には適用しない |
| `reuseMBARgraphQ` | `False` | MST/MST+kNNの点生成で `MBARgraph.json` を再利用し、なければ作成する |
| `reuseMBARweightQ` | `False` | `MBARweight.csv` をMBAR係数の初期値として読み込む |
| `exportxlist` | `False` | 実際に使った最適化用の the discrete sampling points(離散サンプリング点)を `-ox` の指定先へ書き出す |
| `exportSDinfo` | `True` | ウィンドウごとの統計・分布パラメータを CSV 出力 |
| `importSDinfo` | `False` | 2 次元以上の通常 MBAR で既存の統計情報 CSV を読む。1 次元または UI では警告して無効化し、トラジェクトリから計算 |
| `exportLikelihoodQ` | `False` | ウィンドウごとの正規分布と修正歪正規分布の対数尤度を比較 |
| `whileNmax` | `1000000` | 各 EM 試行の反復ループ上限。正の整数。初回更新は別に行い、その後の更新を最大この回数まで許可。上限内に収束しなければ警告してその試行をスキップ |

未使用だった `fthreshold` は削除しました。旧設定ファイルに指定が残っている場合は、その行を削除してください。指定すると廃止を説明して異常終了します。収束閾値 `sND_llhTh` や MBAR の `tol` に置き換える設定ではありません。

グラフの再利用時は、保存された重みや計算設定が現在と一致するか照合せず、そのまま使用します。そのため結果が変わる場合があります。再作成するにはファイルを削除してください。このJSONはSHS4pyのpickleグラフとは異なる形式です。グラフ再利用はMSTまたはMST+kNNの点生成で使用し、`-x`、標本MBAR、umbrella integrationとは併用できません。係数の再利用は既存CSVを最適化前の初期値として読み込み、その後の最適化は行います。現在の全windowに対応する有限の係数が必要です。形式や次元の不正はエラーになります。

### ブートストラップの誤差評価設定

| 設定 | 既定値 | 内容 |
|---|---|---|
| `bootstrapQ` | `False` | 分布モデル MBAR のノンパラメトリック・移動ブロック・ブートストラップを有効化 |
| `bootstrapN` | `1000` | 元計算を除く反復数。2 以上の整数 |
| `bootstrapBlockLength` | `None` | 有効化時に明示必須。フレーム数単位の正の整数で、全ウィンドウの標本数以下 |
| `bootstrapSeed` | `0` | 非負整数の seed。反復・メタ情報の元番号・抽出／推定の用途別に乱数系列を分離 |
| `bootstrapReference` | `"minimum"` | `"minimum"`、`"mean"`、`"point"` のいずれか。7.8 節参照 |
| `bootstrapReferenceIndex` | `None` | `"point"` のとき必須。`-p` の PMF 評価点の 0 始まり行番号 |
| `bootstrapOutput` | `"./MBAR_bootstrap"` | 新規の結果ディレクトリ。親は既存、指定先自体は未作成であること |
| `bootstrapSaveReplicates` | `False` | 元計算と全反復の基準合わせ前後の PMF を `replicates.npz` に保存 |

元トラジェクトリと分布モデル MBAR、および乱数系列 API 用の NumPy 1.17 以上が必要です。`importSDinfo=True`、`normalMBARQ=True`、Umbrella Integration との併用は、1 次元の場合も含めて拒否します。新しい依存パッケージはありません。

### 推奨設定とコードの既定値

- 推奨する既定値は `dist_ApproxQ=False`、`chkSkewnessQ=True`、`NiterSkew=10` です。設定ファイルで明示した値が優先されます。
- 本番計算では `dist_ApproxQ=False`。`True` は高速化のための実験的機能です。
- 通常は `chkSkewnessQ=True` で歪度を確認します。速度重視なら正規分布（`SkewNormalDistQ=False`）、精度を重視する場合は歪み分布（`SkewNormalDistQ=True`）の利用を検討します。後者が常に精度を保証するわけではありません。`SkewNormalDistQ` の既定値は `False` のままで、歪み分布の EM 推定は自動では有効になりません。
- `skewnessTH` は対象系に合わせて設定してください。歪度が 1.0 を超える場合、歪みが大きすぎて歪み分布で適切にモデル化できない可能性があります。これはコードの切替閾値 `0.5` とは別の注意であり、自動停止する条件ではありません。
- `NiterSkew` の推奨値・既定値は **10** です。計算時間が問題になる場合は **1** での計算を検討します。
- まずは `sND_llhTh`、`tol`、the discrete sampling points(離散サンプリング点)の生成法、`MBAR_Ninternal`、`kNN_number`、`distmin`、`indicatorRange` の既定値を使い、対象系で妥当性を確認してください。
- 分布パラメータ・the discrete sampling points(離散サンプリング点)・最適化の妥当性は、対象系と利用可能なデータで確認してください。

旧設定からの移行時は、歪度・尖度の計算と統計 CSV 出力が既定で有効になる点に注意してください。旧来の `ave.csv` / `cov.csv` だけを再読込する場合は `chkSkewnessQ=False` を明示するか、`importSDinfo=False` で歪度・尖度を含めて再計算してください。必須 CSV がない場合の異常終了は維持します。`usecupyQ=True` と `usempi=False` の既定値は変更していません。

## 7. モードと並列化

### 7.1 CuPy と CDF 近似

EM の対数尤度は、CDF 値の和ではなく **CDF の対数の和**を使うよう修正しました。正確な CPU 評価では SciPy の `log_ndtr`、GPU 評価では存在すれば CuPy の `log_ndtr`、なければ上記の明示的な CPU 互換経路を使います。収束判定と初期値試行間の選択に使う尤度が変わるため、旧実行と分布推定・ブートストラップ結果が変わり得ます。統計キャッシュは再計算し、新旧結果を混在させないでください。`dist_ApproxQ=True` では近似 CDF を維持してその対数を加算します。近似確率が 0・非有限・範囲外なら `dist_ApproxQ=False` を勧める説明付きエラーとし、密度の底上げや正確な CDF への無通知の置換は行いません。EM 試行の採用には引き続き最適化成功が必要で、未収束の最適化結果を採用する一般化 EM はまだ導入していません。

| `usecupyQ` | `dist_ApproxQ` | 動作 |
|---|---|---|
| `False` | `False` | CPU 実行。CuPy / cupyx は import しない |
| `False` | `True` | 近似には CuPy と GPU モードが必要である旨を表示して異常終了 |
| `True` | `False` | CuPy を import。CDF には SciPy / cupyx の関数を使用 |
| `True` | `True` | CuPy を import。CDF に Bhaduri–Jennings の近似式を使用 |

GPU モードで CuPy または必要な cupyx 関数を import できない場合、説明付きの `SystemExit` で異常終了します。CPU への自動フォールバックはありません。初期チェックは import の可否であり、GPU の実在・メモリ量・実計算の成功まで保証するものではありません。

このチェックは本計算の分岐前に行われます。正規分布だけを使う場合や Umbrella Integration の場合も、CuPy なしなら両フラグを `False` にしてください。

### 7.2 正規分布 / 歪み分布

正規分布を使い、歪度も確認する設定:

```text
chkSkewnessQ True
SkewNormalDistQ False
dist_ApproxQ False
```

歪度評価も省略する場合は `chkSkewnessQ=False` とします。CPU なら `usecupyQ=False` も指定してください。

歪度を評価し、必要なウィンドウで歪み分布を使う設定:

```text
chkSkewnessQ True
SkewNormalDistQ True
skewnessTH 0.5
NiterSkew 10
dist_ApproxQ False
```

両方 `True` にしても、閾値未満のウィンドウは正規分布のままです。歪み分布を CPU で推定する場合は `usecupyQ=False`、`dist_ApproxQ=False` を併用します。

歪み分布の推定では、平均を引いてから `SQ` で変換した座標を使います。1 次元では実装上、次の変換を行います。

$$
\mathrm{SQ}=\begin{bmatrix}\sigma^{-2}\end{bmatrix},
\qquad q=\frac{x-\bar{x}}{\sigma^2}.
$$

ここで $\sigma^2$ は既存の `np.std` と同じ母分散（`ddof=0`）です。標準偏差の逆数 $1/\sigma$ による変換ではありません。2 次元以上は従来どおり、共分散の固有値 $\lambda_k$ と固有ベクトルによる $1/\sqrt{\lambda_k}$ の変換です。保存される `xi` などを元の座標系の値と同一視しないでください。

トラジェクトリの 1 次元分散が 0、または多次元の共分散固有値に 0 が含まれる場合は、解析・データ処理に問題があるものとして**説明付きエラーで終了**します。負値・NaN・Inf も拒否します。逆数・逆行列を計算する前に検査し、不正なウィンドウを黙って除外したり、分散を微小値に置き換えたりはしません。0 判定に近似許容値は使わず、正の微小な分散・固有値は受け付けます。

**歪み分布の推定は補助ファイルを書き出します。既存ファイルは番号付きバックアップへリネームしますが、入力パス自体の内容が変わる場合があるため、実行前に [バックアップの注意](#91-歪み分布推定時の補助ファイル)を必ず確認してください。** B03 の 1 次元 `SQ` 未初期化、B04 の 1 次元 UI 勾配は修正済みです。統計情報再読込などの別の制約は残っています。

### 7.3 最適化用の the discrete sampling points(離散サンプリング点)の優先順位

上から順に最初に該当した経路を使います。

1. `normalMBARQ=True`: 全ウィンドウの標本を使用。
2. `-x` が指定されている: 指定されたthe discrete sampling points(離散サンプリング点)を使用。
3. `makexlistMSNQ=True`: MST のthe discrete sampling points(離散サンプリング点)を生成。
4. `makexlistMSNkNNQ=True`: MST+kNN のthe discrete sampling points(離散サンプリング点)を生成。
5. `makexlistQ=True`: 平均・中点によるthe discrete sampling points(離散サンプリング点)を生成。
6. いずれにも該当しない: `-p` の PMF 評価点をそのまま使用。

したがって、`-x` より `normalMBARQ` が優先されます。`makexlistQ=True` を使うには、優先順位が上の 2 つの生成フラグを `False` にしてください。

MST / MST+kNN の辺重みは、2 つのウィンドウの平均点 $\bar{\boldsymbol{s}}_i$（`ave`）で相互の密度を評価して作る $w_{ij}=\min\!\left(-p_i(\bar{\boldsymbol{s}}_j),-p_j(\bar{\boldsymbol{s}}_i)\right)$ です。通常の座標 Euclidean 距離による kNN とは異なります。コード上の関数・設定名は `MSN` ですが、利用している処理は minimum spanning tree です。

現実装の MST 系の the discrete sampling points(離散サンプリング点)は、最初のウィンドウの平均を 1 点入れた後、選んだ辺の内部点を加えます。全ウィンドウの平均が必ず入るわけではありません。

### 7.4 標本を直接使うモード

```text
normalMBARQ True
importSDinfo False
```

全ウィンドウのトラジェクトリをメモリに保持し、最適化に使います。PMF 評価では各評価点の `indicatorRange` 未満にある標本を数え、`distmin` 未満の分布密度のウィンドウを除外します。

このモードでは全ウィンドウの標本を最適化に使います。ただし、PMF 評価方法は分布モデルの計算とは異なり、密度によるウィンドウ除外や有限半径内の標本カウントを行います。他ライブラリとの数値的一致を前提にせず、比較する場合は評価方法と条件を揃えてください。

### 7.5 周期座標

2 次元の角度を `[-pi, pi]` とする記述例:

```text
allperiodicQ True
periodicmin np.array([-np.pi,-np.pi])
periodicmax np.array([np.pi,np.pi])
```

`periodicQlist` を指定しなければ、従来どおり `allperiodicQ` を全次元に適用します。`True` なら全要素 `True`、`False` なら全要素 `False` のリストになります。

第 1 次元を角度、第 2 次元を非周期の距離とする例:

```text
periodicQlist [True,False]
periodicmin np.array([-np.pi,0.0])
periodicmax np.array([np.pi,0.0])
```

- 明示した `periodicQlist` が `allperiodicQ` より優先します。混在リストを指定すれば、`allperiodicQ=False` が書かれていても周期次元は有効です。
- 設定読込後の `allperiodicQ` は `any(periodicQlist)` となります。全要素 `False` のときだけ `False`、一つでも `True` があれば `True` です。
- リストは `dim` 個の真偽値を指定してください。タプル・1 次元 NumPy 配列も使えますが、`1` / `0` や文字列を真偽値の代わりには使えません。`dim` は正の整数に限定します。
- 周期次元がある場合、上下限は少なくとも `dim` 要素を持つ 1 次元の数値配列にします。周期次元では上下限と周期幅が有限で、`periodicmax > periodicmin` が必須です。不正な設定は入力解析時に異常終了します。
- 非周期次元は座標をそのまま使い、仮の周期幅を推定しません。例の第 2 次元の `0.0` は未使用の位置埋めで、上下限を同じ値にして構いません。
- この指定は元の CV に対するものです。トラジェクトリ・平均・分布評価・拘束エネルギー・生成点・UI 勾配の周期補正に共通して適用します。MPI でも全 rank で同じ設定を正規化します。

EM では、元の CV のトラジェクトリを拘束中心の周りに展開してから `SQ` で変換し、その後は CPU / CuPy とも単純な `X - xi` を使います。`SQ` は次元を混合し得るため、変換後の座標に元の周期幅やマスクを再適用しません。**従来の CPU 側にあった変換後の追加周期補正は削除しており、周期系の CPU 歪み分布推定は以前の結果から変わる可能性があります。** 非周期系の EM と、CuPy 側の既存の座標差計算は変更していません。

統計 CSV には周期設定を保存しません。再読込では、保存時と同じ周期フラグ・上下限を使ってください。設定を変更した場合や、旧 CPU の追加周期補正で推定した歪み分布を使っている場合は、`importSDinfo=False` でトラジェクトリから再計算してください。

混在系と手動で展開した非周期データの PMF、統計再読込、実 MPI、および CPU / NumPy で模擬した CuPy の EM 座標差・期待値・尤度は回帰テストで照合しています。**実 GPU 上での精度・互換性の検証は別途必要です。**

### 7.6 MPI と CPU のプロセス並列

設定例:

```text
usempi True
usecupyQ False
dist_ApproxQ False
parallelPy 1
```

起動例:

```bash
mpiexec -n 4 python3 MBAR_sND.py -i input.dat -m meta.dat -p point.dat
```

- ウィンドウ解析、バイアス・分布の行列計算、PMF 評価が分散されます。
- MBAR の L-BFGS-B 最適化自体は rank 0 で実行されます。
- CPU の `parallelPy` は EM 評価用です。MPI 全体のプロセス数や BLAS スレッド数ではありません。
- MPI と CPU プロセス並列を併用するとプロセス数が増えるため、まず `parallelPy=1` で確認してください。
- GPU を併用し、`Ngpus != 1` の場合は rank ごとに `rank % Ngpus` の GPU を選びます。
- `Ngpus=1` の場合は明示的なデバイス選択を行わず、CuPy の現在のデバイスを使います。
- 既定のグラフ生成は NetworkX を必要とします。
- MPI の結果比較・GPU 割当・性能の推奨構成は未確定です。

### 7.7 Umbrella Integration

**Umbrella Integration はテスト計算用の逐次処理です。通常は `usempi=False` で実行してください。** `calcUmbInt` 内の積分・勾配評価では MPI 通信やプロセス並列を使いません。B02 の未初期化 `comm` エラーも修正済みです。

```text
calcUmbrellaIntegration True
usempi False
usecupyQ False
dist_ApproxQ False
importSDinfo False
exportSDinfo False
```

通常のウィンドウ解析後、`point.dat` の隣接点を直線で結び、勾配の内積を SciPy の `quad` で積分します。

- `usempi=True` で起動した場合も、積分は root の 1 プロセスだけが全ウィンドウを使って行います。他の rank は積分・出力を行いません。
- ウィンドウ解析など積分前の MPI 処理と、通常の MBAR の並列化は変更していません。`parallelPy` による EM 評価も積分とは別の設定です。
- 逐次化は積分処理の MPI・プロセス並列を無効にするものです。NumPy / BLAS などのライブラリのスレッド数や CPU affinity を設定するものではありません。
- 最初の評価点の PMF は 0。
- MBAR と異なり、出力後に最小値を 0 へ移す処理はありません。
- 隣り合う同一点を入れないでください。方向ベクトルの計算で 0 除算になります。
- これは経路積分であり、任意順の多次元格子をそのまま渡す用途とは異なります。
- この分岐では MBAR 重み・最適化用の the discrete sampling points(離散サンプリング点)・統計情報 CSV の出力処理を呼びません。
- 1 次元の勾配は $g(x)=\beta^{-1}\sigma^{-2}(x-\bar{x})-K_{00}(x-r)$ で計算します。$\bar{x}$ は `ave`、$r$ は `ref` です。`sigmainv` は $1/\sigma$ なので、2 乗して分散の逆数として使います。1 次元では `covinv` を参照しません。多次元は従来どおり共分散逆行列を使います。
- 周期座標では、平均からの差と拘束中心からの差をそれぞれ周期補正してから勾配を計算します。

### 7.8 ブートストラップによる誤差評価

ブロック長を明示して有効化します。

```text
bootstrapQ True
bootstrapN 1000
bootstrapBlockLength 100
bootstrapSeed 12345
bootstrapReference 'mean'
pmfDensityMin 0.0
bootstrapOutput './MBAR_bootstrap'
bootstrapSaveReplicates False
```

有効な分布モデル MBAR の設定に追加してください。上のブロック長は記述例であり、特定のトラジェクトリへの推奨値ではありません。CPU では `usecupyQ=False`、`dist_ApproxQ=False` を使います。まず 200 反復程度で試運転し、反復数を増やしたときの誤差・区間端点の安定性を確認してください。反復回数と同じだけ計算コストが増えることに注意してください(つまりbootstrapN 1000を指定すると大体1000倍の計算コストがかかります)。歪正規分布での解析はおすすめできません。

#### 再標本化と分布の再推定

各ウィンドウ内で独立に抽出し、ウィンドウ自体は抽出し直しません。連続ブロックの開始位置を `0` から `N_i - ブロック長` の全候補から復元抽出し、連結後に末尾を切って元と同じ `N_i` フレームにします。末尾から先頭へ循環するブロックは使いません。同じフレームの全 CV を一緒に抽出し、CV 間の対応を維持します。

時間相関に適したブロック長を指定し、長さを変えた場合の感度も確認してください。長さ 1 はフレームを独立と扱える場合に限ります。相関時間の自動推定、平衡化除去、ウィンドウ間の依存関係のモデル化は行いません。レプリカ交換などでウィンドウ間にも相関がある場合は、その依存に対応した再標本化設計が必要で、独立抽出だけでは不十分です。

各反復で平均、分散・共分散、歪度を再計算し、有効化されていて閾値に達した場合は歪み分布を EM で再推定します。その後 MBAR を再最適化し、同じ評価点の PMF を求めます。正規／歪み分布の選択も毎回判定し、各ウィンドウでの歪み分布選択回数・割合を記録します。

各ブートストラップ反復の MBAR の `flist` 初期値には、元データで収束した計算結果（反復 0）をメタ情報のウィンドウ順で使います。毎回同じ係数ベクトルをコピーし、直前の反復結果には置き換えません。元データの計算とブートストラップ OFF の計算では従来の初期化を維持します。再利用するのは MBAR の初期係数のみで、再抽出後の分布と規格化は再計算します。EM の分布パラメータの初期値を変更するものではありません。

the discrete sampling points(離散サンプリング点) `xlist` は、明示的な `-x` を含む通常の優先順位に従い、**元計算から一度だけ用意し、全反復で同じ座標に固定**します。したがって、得られる誤差は選んだネットワーク・離散化に条件付けられたもので、ネットワーク再生成による変動は含みません。

反復は順番に実行し、各反復内では既存の MPI／CuPy 経路を利用できます。反復単位の追加並列化はしません。乱数抽出は rank ではなく seed・反復番号・メタ情報の元番号で決まり、分布推定とブロック抽出の系列も分離します。rank 数を変えても抽出は同じですが、浮動小数点の集約順による微小差はあり得ます。

#### 密度下限と共通有効領域

分布モデル MBAR の下限は、PMF 計算に使う次の対象密度に、**バイアス分母で割る前に**適用します。

$$
\begin{aligned}
P_{\mathrm{model}}(\boldsymbol{s}) &= \sum_i p_i(\boldsymbol{s})c_i,\\
\operatorname{valid}(\boldsymbol{s}) &\iff
P_{\mathrm{model}}(\boldsymbol{s})>\texttt{pmfDensityMin}.
\end{aligned}
$$

密度は下限より厳密に大きい必要があります。既定の `0` でも密度 0 は常に除外し、有限の高エネルギー番兵値は使いません。この規格化密度は `xlist` に依存するため、正の下限を普遍的な物理単位の密度と解釈せず、離散化に応じてスケールを確認してください。`distmin` は引き続き標本直接使用モードのウィンドウ別下限で、別の設定です。

誤差統計には、**元計算と全反復で下限を満たした共通評価点だけ**を使います。全反復後に共通領域を決め、基準計算と統計計算の全反復で同じ領域を使います。それ以外の点は PMF・統計の 5 列すべてを NaN にします。`n_valid` は元計算を除く有効反復数なので、元計算だけ無効な点では `bootstrapN` と等しくても共通有効点ではありません。

いずれかの計算で有効 PMF 点が一つもない場合、または最終的な共通領域が空の場合は異常終了します。負・非有限の密度、不正なバイアス分母、数値計算の失敗も異常終了します。MBAR最適化の失敗は `chkMBARconvQ` に従い、失敗反復の無通知の除外や抽出し直しは行いません。

#### 3 種類の PMF 基準

| `bootstrapReference` | 基準 |
|---|---|
| `'minimum'` | **元計算の**有効最小 PMF の位置を探し、元計算・全反復で同じ評価点番号を使う。同値なら最初の点。各反復の最小値ではない |
| `'mean'` | **共通有効評価点集合**で各計算の PMF を算術平均し、それぞれから引く。密度・積分重みは使わない |
| `'point'` | `bootstrapReferenceIndex` で指定した `-p` の 0 始まり行番号の PMF を各計算から引く |

固定した最小位置・指定点は元計算と全反復で有効でなければ異常終了し、基準を変更して続行しません。「平均」は **PMF 値の平均**であり、平均座標での PMF ではありません。

基準合わせ後の反復値を $\Delta F_b(\boldsymbol{s})$ とすると、標準誤差（`bootstrap_se`、`ddof=1` の標本標準偏差）は次のとおりです。

$$
\begin{aligned}
\overline{\Delta F}(\boldsymbol{s}) &=
\frac{1}{B}\sum_{b=1}^{B}\Delta F_b(\boldsymbol{s}),\\
\mathrm{SE}_{\mathrm{boot}}(\boldsymbol{s}) &=
\sqrt{\frac{1}{B-1}\sum_{b=1}^{B}
\left(\Delta F_b(\boldsymbol{s})-\overline{\Delta F}(\boldsymbol{s})\right)^2}.
\end{aligned}
$$

**さらに $\sqrt{B}$ では割りません。** 平均と 2.5・97.5 パーセンタイルは元計算を含めず、$B$ 回の反復から計算します。パーセンタイルは NumPy 既定の線形補間です。これは点ごとのパーセンタイル区間で、曲面全体を同時に覆う 95% 信頼帯ではありません。固定基準点の誤差が 0 になるのは定義によるもので、絶対自由エネルギーが既知であることを意味しません。

#### 出力と失敗記録

新規の `bootstrapOutput` ディレクトリに次を保存します。

| ファイル | 内容 |
|---|---|
| `summary.csv` | ヘッダー付き `CV1, ..., CVdim, pmf_original, bootstrap_mean, bootstrap_se, ci95_low, ci95_high, n_valid, common_valid` |
| `xlist.csv` | 実際に固定して使った離散サンプリング点。ヘッダーなし |
| `status.json` | 状態・進捗、seed、正規化済み設定の Python 表現、ブロック方式、NumPy 版、MPI 数、スクリプトの SHA-256、ウィンドウ情報、基準・共通点番号、モデル選択回数・割合 |
| `replicates.npz` | 任意保存。配列 `points`、`raw_pmfs`、`aligned_pmfs`、`valid`、`common_valid`。PMF の行 0 は元計算、1～B は反復。raw は基準差引き前 |
| `rank_<rank>_failure.json` | 失敗時の rank、反復番号（0 は元計算）、seed、エラー |

`common_valid` は 1／0 です。`aligned_pmfs` では共通領域外を全行 NaN にし、`valid` は各計算の元の有効マスクを保存します。成功後、通常の `-o` には**選んだブートストラップ基準に合わせた元計算 PMF**を共通領域外 NaN で出力し、`MBARweight.csv` には元計算の係数を保存します。`exportxlist=True` なら `-ox` にも固定点を出力します。

ブートストラップ中は **元計算も含めて**統計 CSV と EM 補助出力を無効化し、`exportSDinfo` に関係なく元トラジェクトリを一度読み込んで再標本化用に保持します。一時的な再標本化トラジェクトリファイルは作りません。結果ディレクトリは既存なら拒否します。通常出力先は互いに異なり、このディレクトリの外に置き、入力を上書きしない必要があります。ただし、通常の `-o`・重み・有効な `-ox` の過去の出力は、計算成功後に上書きされ得ます。

全体成功を表すのは `status: "complete"` だけです。MPI worker の失敗で全体を Abort した場合、root の状態が `"running"` のまま残ることがあるため、失敗記録とプロセス終了コードも確認してください。エラー時に再試行はしません。過去の出力は削除せず、特に最終ファイル書込中の失敗では部分出力が残る場合があります。進捗記録は再開用チェックポイントではありません。

メモリには、各 MPI rank の元トラジェクトリ、root のおよそ `(B + 1) * 評価点数` の PMF、通常の MBAR 行列が必要です。この方法が評価するのは、選んだ再標本化・分布モデルの仮定の下での有限標本誤差です。平衡化、未訪問状態、分布モデルの系統誤差を保証付きで評価する方法ではありません。

## 8. 出力ファイル

`exportLikelihoodQ True` では、作業ディレクトリの `likelihood.csv` に
トラジェクトリのパス、正規分布の対数尤度、修正歪正規分布の対数尤度を
ヘッダーなしの3列で出力します。同じ標本について元のCV座標で計算した
**対数尤度の総和**であり、歪正規分布には座標変換のヤコビアンを含みます。
正規分布は既存の分散・共分散（1次元は `ddof=0`、多次元は `ddof=1`）を
使用し、共分散を最尤推定し直しません。周期標本はウィンドウの参照点に
合わせて展開します。歪正規分布には既存EMと同じ修正CDF式・近似設定を使います。

このオプションはMBARで使用するモデルを変更しません。歪正規モデルがない場合は、
MBARで歪正規モデルを無効にしていても比較用に別途フィッティングします。
追加計算には時間がかかる場合があり、全EM試行が失敗すると計算は異常終了します。
統計を読み込む場合はトラジェクトリを再読込し、保存済み正規モデルと、
読み込んだ歪正規パラメータを評価します。保存済みモデルの
評価と追加フィッティングはパス付きで標準出力に表示します。トラジェクトリの
欠落や不正なモデルはエラーです。

`importSDinfo=True` かつ `chkSkewnessQ=True`、`SkewNormalDistQ=True` のときは、
読み込んだ歪正規パラメータを歪度の閾値に関係なくそのまま使用します。
JSONによる確認は行いません。正規分布の代替パラメータが保存されている場合も
そのまま評価するため、保存値が比較したいモデルであること、データ・参照点・
周期設定が保存時と一致することを確認してください。歪正規パラメータを
読み込まない設定では比較用にフィッティングし、その結果は統計CSVに保存しません。
読み込みが必要なCSVやウィンドウのデータがない場合はエラー終了します。

ブートストラップ併用時は再標本化前の元データのみ出力し、各反復は出力しません。
既存の `likelihood.csv` は上書きしますが、入力・統計ファイル・他の出力との
重複は禁止します。ファイルは後続のMBAR・ブートストラップ計算の完了前に書かれます。
このオプションが有効で、EM補助出力先がトラジェクトリと一致する場合は、
元のパスに `.qlist` を付けた名前へ出力します。

出力は基本的にヘッダーなしのカンマ区切りです。PMF・重み・統計情報などの既存ファイルは上書きされます。歪み分布推定の補助ファイルだけは、既存ファイルを番号付きバックアップへリネームしてから作成します。

| 出力 | 内容・条件 |
|---|---|
| `-o` の指定先（既定 `MBAR_PMF.csv`） | `座標1, ..., 座標dim, PMF`。`-p` の順に出力 |
| `./MBARweight.csv` | 通常の MBAR 経路で出力。メタ情報順に `UI.filename`（トラジェクトリファイル名）と内部係数 `f_i` を保存 |
| `./MBARgraph.json` | `reuseMBARgraphQ=True` で存在しない場合に作成。存在する場合は変更せず読み込む |
| `-ox` の指定先（既定 `xlist.csv`） | `exportxlist=True` の MBAR 経路で出力。`dim` 列の最適化用の the discrete sampling points(離散サンプリング点) |
| `ave.csv`, `cov.csv` | `exportSDinfo=True` の MBAR 経路で出力 |
| `skewness.csv`, `kurtosis.csv` | 上記に加えて `chkSkewnessQ=True` の場合 |
| `xi.csv`, `eta.csv`, `Psi.csv`, `Omega.csv`, `SQ.csv` | 上記に加えて `chkSkewnessQ=True` かつ `SkewNormalDistQ=True` の場合 |
| 歪み分布推定の補助ファイル | 入力パス中の `step` をすべて `qlist` に置換したパス。平均差し引き・`SQ` 変換後の標本座標 |

### PMF と内部係数

- ブートストラップを使わない通常の MBAR は有効評価点上の最小値を差し引きます。ブートストラップでは 7.8 節の基準を使います。どちらも絶対自由エネルギーではありません。
- 対象密度が `pmfDensityMin` 以下の点は、従来の有限番兵値 `1.0e30` ではなく NaN にします。全点無効なら平坦な 0 の PMF を作らず異常終了します。標本直接使用モードでは下限の対象は $P_{\mathrm{model}}$ ではなく $1/N_i$ で重み付けした標本カウントです。このモードのブートストラップは未対応です。
- 無効点は最小値の基準から除外し、警告します。それ以外の有効 PMF は有限である必要があります。
- `MBARweight.csv` の第 2 列は確率そのものではありません。係数は $\max_i f_i=0$ になるようシフトされます。
- 非 MPI / MPI ともメタ情報の元の行順です。MPI 集約後は元の番号でウィンドウ列を並べ直してから全 rank へ配布し、計算・統計出力・重み出力に使います。
- 第 1 列は従来の整数番号から、メタ情報に指定したトラジェクトリファイル名へ変更しました。カンマを含む名前は CSV の引用符で保護します。`reuseMBARweightQ=True` のときだけ初期値として読み込みます。外部ツールで全列を数値として読む処理は修正が必要です。ヘッダーはありません。

### 統計情報 CSV の形式と保存場所

各行は次の形式です。

```text
トラジェクトリファイルパス, 数値1, 数値2, ...
```

保存と再読込は、同じ設定・同じデータ定義を使います。

| CSV | 1 次元の復元型・意味 | 2 次元以上の復元型・意味 |
|---|---|---|
| `ave.csv` | 長さ 1 の平均ベクトル | 長さ `dim` の平均ベクトル |
| `cov.csv` | スカラーの**標準偏差 $\sigma$**（分散ではない） | `dim` × `dim` の共分散行列 |
| `skewness.csv`, `kurtosis.csv` | スカラー | スカラー |
| `xi.csv` | 長さ 1 の位置ベクトル | 長さ `dim` の位置ベクトル |
| `eta.csv` | スカラー | 長さ `dim` のベクトル |
| `Psi.csv`, `Omega.csv` | スカラーのモデルパラメータ | `dim` × `dim` のモデル行列 |
| `SQ.csv` | 1 × 1 行列。$\begin{bmatrix}\sigma^{-2}\end{bmatrix}$ | `dim` × `dim` の座標変換行列 |

- ベクトルは成分順、行列は NumPy の `flatten()` の順で保存します。`xi` / `eta` / `Psi` / `Omega` は既存実装と同じ座標系・定義を維持します。
- 保存先・読込先はともに、メタ情報の**最初のウィンドウのトラジェクトリファイルのディレクトリ**です。全ウィンドウの行をここにまとめます。ディレクトリ部分がないパスなら実行ディレクトリになり、ルート直下にはなりません。明示的な保存先 CLI オプションはありません。
- 必須ファイルは上の出力条件と同一です。正規分布のみなら 2 種類、歪度評価ありなら 4 種類、歪み分布も有効なら 9 種類です。使わない追加 CSV は読みません。`SkewNormalDistQ=True` だけでは歪み分布は有効になりません。
- キーは実行ディレクトリを基準に絶対パス化・正規化し、シンボリックリンクも解決して照合します。同じ実体を指す相対 / 絶対パスを利用できます。旧 CSV の相対キーを使う場合は、保存時と同じ実行ディレクトリを維持してください。
- 旧 CSV の数値定義は変更していません。旧版の 1 次元 `SQ.csv` の `[数値]` 表記も受理します。新版は括弧のない数値を書きます。旧版が最後のウィンドウのディレクトリへ保存した CSV は、**最初のウィンドウのディレクトリへ必要な一式を移動**してください。別ディレクトリは自動探索しません。
- 必須ファイルやメタ情報に対応するキーの欠落、正規化後の重複キー、列数不一致、非数値・非有限値、不正な標準偏差・共分散などは、対象を示して終了コード 1 で異常終了します。トラジェクトリの再解析へ自動フォールバックしません。
- **1 次元（`dim=1`）および Umbrella Integration（`calcUmbrellaIntegration=True`）はテスト計算用のため、統計再読込を行いません。** `importSDinfo=True` を指定しても、無効化したことを警告し、元のトラジェクトリから統計情報を計算して続行します。MPI 起動時の警告は root のみです。統計 CSV は読みませんが、トラジェクトリと力定数の入力は必要です。統計の保存設定 `exportSDinfo` は変更しません（UI は従来どおり保存経路を呼びません）。
- 2 次元以上の通常 MBAR では、保存した統計を `importSDinfo=True` で再利用できます。必須ファイル・キー欠落時の異常終了も維持します。生の `data` は保存しないため、UI でない多次元の `normalMBARQ=True` と再読込の併用は、必要情報の不足を説明して異常終了します。

## 9. 注意点とトラブルシューティング

### 9.1 歪み分布推定時の補助ファイル

**補助出力先に既存ファイルがある場合、自動的に番号付きバックアップへリネームします。**

歪み分布推定では、次の文字列置換で出力パスを作ります。

```text
入力パス.replace("step", "qlist")
```

- 出力先が既に存在する場合、`出力ファイル名.back1`、`.back2`…の順に調べ、最初の空き番号へリネームしてから新しい補助ファイルを書きます。例えば `qlist0.dat.back1` です。
- 既存バックアップは上書きしません。バックアップ先のディレクトリやリンク切れのシンボリックリンクも使用済みの番号として扱います。
- リネーム時は `Backup: 元のパス -> バックアップ先` をログに表示します。リネームや書き込みに失敗した場合は例外で停止します。書き込み失敗時も、リネーム済みの旧内容はバックアップに残ります。
- 入力パスに `step` が一度もなければ、**入力トラジェクトリ自体を `.back番号` へリネームし、元の入力パスに変換後の座標を出力します**。元データはバックアップに保存されますが、同じ入力パスで再実行すると元のトラジェクトリを読むことにはなりません。再計算には元のトラジェクトリを復元して使ってください。`.back1` などの拡張子は通常の入力形式ではありません。
- ディレクトリ名に含まれる `step` も置換されます。
- 置換先ディレクトリが存在しなければ出力に失敗します。
- 補助ファイルの中身はカンマ区切りですが、拡張子は入力のままです。`.dat` でも空白区切りとは限りません。
- `exportxlist` や `exportSDinfo` を `False` にしても、この出力は止まりません。

例外として、`bootstrapQ=True` は元計算・全反復の EM 補助出力を明示的に無効化し、統計 CSV も出力しません。

例えばディレクトリに `step` を含まない `./data/step0.dat` は `./data/qlist0.dat` に出力されます。既存の `qlist0.dat` は最初の空き `.back番号` に移動します。このバックアップ処理の対象は B01 の補助出力のみで、PMF・重み・統計情報などには適用しません。同じ出力先への複数プロセスからの同時書き込みは避けてください。

### 9.2 設定の組合せ・数値計算

| 症状・条件 | 確認事項 |
|---|---|
| CuPy がないというエラー | CPU 実行なら `usecupyQ` と `dist_ApproxQ` の両方を `False` にする |
| `Temp` / `k_B` / `N_A` の属性エラー | 3 項目を設定ファイルに追加する |
| `networkx` の import エラー | 導入するか、MST 系フラグを無効化し、明示的な `-x` または評価点を使う |
| 次元不一致・行列積エラー | トラジェクトリは先頭列を除いて `dim` 列、the discrete sampling points(離散サンプリング点)は `dim` 列、力定数は `dim` × `dim` にする |
| 特異行列・NaN・複素数・対数や平方根の警告 | 分散 0、標本不足、線形従属、過大な力定数、密度や指数関数の underflow / overflow を確認する |
| 歪み分布が使われない | `SkewNormalDistQ=True` に加えて `chkSkewnessQ=True` も必要。両方が有効な場合だけモデル用 CSV を保存・読込する |
| 1 次元の `SQ` と規格化 | B03 で修正済み。$\mathrm{SQ}=\begin{bmatrix}\sigma^{-2}\end{bmatrix}$ とし、平均を引いた座標を変換する |
| Umbrella Integration の並列設定 | 積分は常に逐次処理。非 MPI の `comm` 初期化エラーは B02 で修正済み |
| 統計情報 CSV が見つからない | 最初のウィンドウのディレクトリと、現在の設定に対応する 2 / 4 / 9 種類の必須ファイルを確認する。旧保存先が最後のディレクトリなら一式を移動する |
| 最適化失敗のエラー | MBAR の `success=False` は既定で異常終了。`chkMBARconvQ=False` では有効な有限解に限り警告して続行する。EM では警告してその初期値の試行をスキップする |
| EM が `whileNmax` 回で収束しない | 警告してその試行をスキップし、次の初期値を試す。全試行で収束しなかった場合は異常終了 |
| PMF に NaN がある | `pmfDensityMin`、密度の underflow、領域の被覆を確認。ブートストラップでは元計算・全反復で有効でない点も除外する |
| ブートストラップの共通領域が空・基準点が無効 | 全反復の密度被覆と下限・基準を確認。失敗反復を黙って除外しない |

B08・B10 で次の失敗処理に統一しました。

- MBAR と EM の SciPy 最適化で `success` を確認します。MBAR の失敗は既定では異常終了し、`chkMBARconvQ=False` なら警告して続行します。採用する結果は解の形状と解・目的関数・勾配の有限性も確認します。
- EM の初回・反復中の xi 最適化は、1 次元・多次元、CPU・GPU 共通で解析勾配を使います。$\boldsymbol{a}=\boldsymbol{\xi}_{\mathrm{ini}}+\Delta\boldsymbol{a}$（`a = ini_xi + da`）に対して勾配は $n\left[B^{-1}(\boldsymbol{a}-\bar{\boldsymbol{x}})+P\boldsymbol{a}-\boldsymbol{v}_{PX}+\boldsymbol{s}\right]$ です。$\boldsymbol{v}_{PX}$ はコード変数 `PX` を表します（1 次元はスカラーの除算・乗算）。最適化された共分散 $B$ の $\boldsymbol{a}$ 依存性による微分項は相殺されます。大標本数での数値差分の桁落ちを避けますが、収束を保証するものではありません。目的関数・許容値・座標変換・周期境界処理は変更していません。
- EM の xi 最適化失敗や `whileNmax` 到達による未収束は、その初期値の試行だけをスキップします。警告にはウィンドウ、MPI rank、試行番号（0 は全標本の平均）、初期 `ini_xi`、失敗理由を表示します。通常計算・ブートストラップ、CPU・GPU 共通です。収束した試行のうち尤度が最大のモデルを採用し、失敗試行の途中結果は使いません。全試行で収束しなかった場合は計算全体を異常終了します。ブートストラップの反復自体はスキップしません。
- EM の尤度・期待値・共分散・最終モデルの非有限値、不正な共分散、成功扱いの最適化結果の不正、その他のエラーはスキップせず異常終了します。上限ちょうどの更新で収束した場合は正常終了できます。
- EM の収束判定は 0 除算を避ける形にしました。更新前後の尤度がともに 0 なら収束、更新前だけ 0 なら更新を続けます。NaN / Inf を収束と誤認しません。
- 入力ファイル欠落、不正な設定行、未指定の次元、参照座標の次元不一致、未対応拡張子などで使われていた引数なしの `exit()` は、説明付きの異常終了へ変更しました。正常な `--help` は終了コード 0 のままです。
- CLI の MPI 実行では、いずれかの rank の異常終了・例外を通知し、複数 rank なら `MPI.COMM_WORLD.Abort(1)` で全体を停止します。待ち合わせ中の他 rank を残さないための処理です。
- MBAR の最適化結果と PMF の有限性を確認してから、重み・PMF を出力します。エラー発生前に作成された統計 CSV や補助ファイルなどは残り得ます。過去の実行の出力ファイルも自動削除しません。

収束成功は解析の妥当性そのものを保証しません。B09 の有限番兵値は廃止し、密度下限による除外を数値計算の失敗とは区別して NaN で明示します。

### 9.3 計算前に確認すること

- 前処理済みデータを使い、ウィンドウ間に十分な重なりがあることを確認する。
- 評価点・最適化用の the discrete sampling points(離散サンプリング点)が対象領域を適切に覆っているか確認する。
- 座標の単位と `K`、`Temp*k_B*N_A` の単位を合わせる。
- 出力ディレクトリを作成し、既存ファイルへの上書きを確認する。
- `normalMBARQ=True` は全標本を保持するため、メモリ使用量に注意する。
- 通常モードでも `ウィンドウ数 × 最適化用点数` の密度行列・バイアス行列などを確保する。MPI でも行列を全 rank に配布する。
- MST 系は全ウィンドウ対のグラフを作るため、大きなウィンドウ数ではコストが増える。
- 1 次元、周期系、MPI、GPU、統計情報再読込などの組合せは、小さな既知例で確認してから本計算へ進む。

## 10. 再現性・引用

### 再現性

歪度評価の標本抽出と EM 初期値の選択に Python の `random` を使います。乱数シードを指定する専用の設定 / CLI はありません。再現性を管理する場合は、使用したスクリプト・入力・依存バージョン・並列構成・乱数の扱いを記録してください。

### 引用・ライセンス

著作者: `Yuki Mitsuta (Osaka Metropolitan Univ.)` mitsutay[at]omu.ac.jp

本プログラムライセンス：MIT
ライセンス全文は [LICENSE](./LICENSE) を参照してください。

**本ソフトウェア / 手法を引用する場合は「Yuki Mitsuta et al. 論文投稿中」を記載してください。** 正式な書誌情報が公開された後は、引用情報をそちらに更新してください。

本研究ではFastMBARの目的関数によるMBAR最適化手法を使用しました。詳しくはFastMBARの文献を確認してください。

参考文献:

1. **本手法 / ソフトウェア:** Yuki Mitsuta et al. 論文投稿中。
2. **MBAR:** Shirts, M. R.; Chodera, J. D. Statistically Optimal Analysis of Samples from Multiple Equilibrium States. *J. Chem. Phys.* **2008**, *129* (12), 124105. DOI: [10.1063/1.2978177](https://doi.org/10.1063/1.2978177).
3. **FastMBAR:** Ding, X.; Vilseck, J. Z.; Brooks, C. L. Fast Solver for Large Scale Multistate Bennett Acceptance Ratio Equations. *J. Chem. Theory Comput.* **2019**, *15* (2), 799–802. DOI: [10.1021/acs.jctc.8b01010](https://doi.org/10.1021/acs.jctc.8b01010).
4. **歪み分布 / EM:** Mondal, S.; Arellano-Valle, R. B.; Genton, M. G. A Multivariate Modified Skew-Normal Distribution. *Stat. Pap.* **2024**, *65* (2), 511–555. DOI: [10.1007/s00362-023-01397-1](https://doi.org/10.1007/s00362-023-01397-1).
5. **Umbrella Integration:** Kästner, J.; Thiel, W. Bridging the Gap between Thermodynamic Integration and Umbrella Sampling Provides a Novel Analysis Method: “Umbrella Integration.” *J. Chem. Phys.* **2005**, *123* (14), 144104. DOI: [10.1063/1.2052648](https://doi.org/10.1063/1.2052648).
6. **CDF 近似:** Bhaduri, R. K.; Jennings, B. K. Note on the error function. *American Journal of Physics* **1976**, *44* (6), 590–592.

