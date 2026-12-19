Imports System
Imports System.Collections.Generic
Imports System.Drawing
Imports System.IO
Imports System.Linq
Imports System.Text
Imports System.Threading.Tasks
Imports System.Windows.Forms

''' <summary>
''' TinyLLM Lab — 極小 Transformer を目で追うためのツール。
''' タブ1: コーパス -> BPE語彙 -> 学習 (損失が見える)
''' タブ2: ベクトル地図 (PCA) と、コサイン類似度で「向きの近さ」を見る
''' タブ3: 生成 (1トークンずつの上位候補) と注意のヒートマップ
''' タブ4: 数値そのもの (埋め込みベクトルの中身、ロジット、重みの大きさ)
''' </summary>
Public Class FormMain
    Inherits Form

    Private tokenizer As New BpeTokenizer()
    Private model As TinyTransformer = Nothing
    Private corpusIds As New List(Of Integer)()
    Private windows As New List(Of Integer())()
    Private rng As New Random(1234)
    Private pcaPoints As List(Of PcaPoint) = Nothing
    Private selectedTokenId As Integer = -1
    ' 学習中は True。学習は別スレッドで回し、画面はフリーズしない。
    Private trainingRunning As Boolean = False
    Private lastCache As ForwardCache = Nothing
    Private lastSteps As List(Of GenerationStep) = Nothing
    Private lastGeneratedIds As New List(Of Integer)()

    '--- タブ1: 学習 ---
    Private WithEvents tabMain As New TabControl()
    Private tabTrain As New TabPage("1 学習")
    Private tabMap As New TabPage("2 ベクトル地図")
    Private tabGen As New TabPage("3 生成と注意")
    Private tabNums As New TabPage("4 数値")
    Private tabModels As New TabPage("5 モデルの保存・比較")

    Private txtCorpus As New TextBox()
    Private WithEvents btnLoadSample As New Button()
    Private WithEvents btnLoadCorpusFile As New Button()
    Private WithEvents btnBuildVocab As New Button()
    Private lblVocabInfo As New Label()
    Private lstVocab As New ListBox()
    Private txtTokenTest As New TextBox()
    Private WithEvents btnEncode As New Button()
    Private txtEncodeResult As New TextBox()
    Private cmbDim As New ComboBox()
    Private cmbContext As New ComboBox()
    Private txtLr As New TextBox()
    Private numSteps As New NumericUpDown()
    Private WithEvents btnInitModel As New Button()
    Private WithEvents btnTrain As New Button()
    Private lblLoss As New Label()
    Private WithEvents pnlLoss As New Panel()
    Private txtLog As New TextBox()

    '--- タブ2: 地図 ---
    Private WithEvents pnlMap As New Panel()
    Private WithEvents lstTokens As New ListBox()
    Private WithEvents btnRefreshMap As New Button()
    Private txtSimilar As New TextBox()
    Private WithEvents pnlVector As New Panel()
    Private lblMapInfo As New Label()

    '--- タブ3: 生成 ---
    Private txtPrompt As New TextBox()
    Private WithEvents btnGenerate As New Button()
    Private chkGreedy As New CheckBox()
    Private numTemp As New NumericUpDown()
    Private numMaxNew As New NumericUpDown()
    Private txtGenerated As New TextBox()
    Private lstSteps As New ListBox()
    Private cmbHead As New ComboBox()
    Private WithEvents pnlAttn As New Panel()
    Private lblAttnInfo As New Label()

    '--- タブ4: 数値 ---
    Private cmbInspect As New ComboBox()
    Private WithEvents btnInspect As New Button()
    Private txtInspect As New TextBox()

    '--- タブ5: モデルの保存・比較 ---
    Private txtModelName As New TextBox()
    Private WithEvents btnSaveModel As New Button()
    Private WithEvents btnLoadModelFile As New Button()
    Private WithEvents btnLoadSelected As New Button()
    Private WithEvents btnDeleteModel As New Button()
    Private WithEvents btnRefreshLibrary As New Button()
    Private WithEvents lstModels As New ListBox()
    Private modelLibraryPaths As New List(Of String)()
    Private lblModelInfo As New Label()
    Private txtCompareToken As New TextBox()
    Private txtComparePrompt As New TextBox()
    Private WithEvents btnCompare As New Button()
    Private txtCompareResult As New TextBox()

    Public Sub New()
        InitializeComponent()
    End Sub

    Private Sub InitializeComponent()
        Me.Text = "TinyLLM Lab — 極小 Transformer を目で追う"
        Me.Width = 1120
        Me.Height = 780
        Me.StartPosition = FormStartPosition.CenterScreen

        tabMain.Dock = DockStyle.Fill
        tabMain.TabPages.AddRange({tabTrain, tabMap, tabGen, tabNums, tabModels})
        Me.Controls.Add(tabMain)

        BuildTrainTab()
        BuildMapTab()
        BuildGenTab()
        BuildNumsTab()
        BuildModelsTab()
    End Sub

    '================ タブ1 ================

    Private Sub BuildTrainTab()
        Dim y = 8
        Dim AddLabel As Action(Of TabPage, String, Integer, Integer) =
            Sub(page As TabPage, text As String, x As Integer, yy As Integer)
                Dim l As New Label() With {.Text = text, .AutoSize = True, .Location = New Point(x, yy)}
                page.Controls.Add(l)
            End Sub

        AddLabel(tabTrain, "学習コーパス (1文=1行。文は「。」で区切られます)", 10, y)
        y += 18
        txtCorpus.Location = New Point(10, y)
        txtCorpus.Size = New Size(520, 210)
        txtCorpus.Multiline = True
        txtCorpus.ScrollBars = ScrollBars.Vertical
        txtCorpus.Font = New Font("Meiryo UI", 10)
        tabTrain.Controls.Add(txtCorpus)
        y += 218

        btnLoadSample.Text = "サンプルを読み込む"
        btnLoadSample.Location = New Point(10, y)
        btnLoadSample.Width = 140
        tabTrain.Controls.Add(btnLoadSample)

        btnLoadCorpusFile.Text = "ファイルを開く…"
        btnLoadCorpusFile.Location = New Point(160, y)
        btnLoadCorpusFile.Width = 140
        tabTrain.Controls.Add(btnLoadCorpusFile)

        btnBuildVocab.Text = "語彙を作る (BPE)"
        btnBuildVocab.Location = New Point(310, y)
        btnBuildVocab.Width = 150
        btnBuildVocab.BackColor = Color.LightBlue
        tabTrain.Controls.Add(btnBuildVocab)

        lblVocabInfo.Location = New Point(470, y + 4)
        lblVocabInfo.AutoSize = True
        lblVocabInfo.Text = "まだ語彙がありません"
        tabTrain.Controls.Add(lblVocabInfo)
        y += 36

        AddLabel(tabTrain, "語彙 (id : トークン) — マージで育ったものほど後ろに並びます", 10, y)
        AddLabel(tabTrain, "トークン化テスト (ここに文を入れて Encode)", 560, y)
        y += 18
        lstVocab.Location = New Point(10, y)
        lstVocab.Size = New Size(520, 130)
        lstVocab.Font = New Font("Meiryo UI", 10)
        tabTrain.Controls.Add(lstVocab)

        txtTokenTest.Location = New Point(560, y)
        txtTokenTest.Width = 380
        txtTokenTest.Text = "みかんは果物です"
        tabTrain.Controls.Add(txtTokenTest)
        btnEncode.Text = "Encode"
        btnEncode.Location = New Point(950, y - 2)
        btnEncode.Width = 80
        tabTrain.Controls.Add(btnEncode)
        txtEncodeResult.Location = New Point(560, y + 30)
        txtEncodeResult.Size = New Size(470, 96)
        txtEncodeResult.Multiline = True
        txtEncodeResult.ScrollBars = ScrollBars.Vertical
        txtEncodeResult.ReadOnly = True
        txtEncodeResult.Font = New Font("Meiryo UI", 10)
        tabTrain.Controls.Add(txtEncodeResult)
        y += 140

        AddLabel(tabTrain, "ベクトル次元 d", 10, y + 4)
        cmbDim.Location = New Point(110, y)
        cmbDim.Width = 60
        cmbDim.DropDownStyle = ComboBoxStyle.DropDownList
        cmbDim.Items.AddRange({"16", "32", "64"})
        cmbDim.SelectedIndex = 1
        tabTrain.Controls.Add(cmbDim)

        AddLabel(tabTrain, "学習率", 180, y + 4)
        txtLr.Location = New Point(240, y)
        txtLr.Width = 60
        txtLr.Text = "0.02"
        tabTrain.Controls.Add(txtLr)

        AddLabel(tabTrain, "ステップ数", 310, y + 4)
        numSteps.Location = New Point(380, y)
        numSteps.Width = 60
        numSteps.Minimum = 10
        numSteps.Maximum = 5000
        numSteps.Value = 200
        tabTrain.Controls.Add(numSteps)

        ' 文脈長: モデルが一度に見られるトークン数。窓の長さ = 文脈長 + 1。
        ' 「モデルを作る」を押したときの値がそのモデルに使われる。
        AddLabel(tabTrain, "文脈長", 450, y + 4)
        cmbContext.Location = New Point(505, y)
        cmbContext.Width = 60
        cmbContext.DropDownStyle = ComboBoxStyle.DropDownList
        cmbContext.Items.AddRange({"8", "16", "32"})
        cmbContext.SelectedIndex = 1
        tabTrain.Controls.Add(cmbContext)

        btnInitModel.Text = "モデルを作る"
        btnInitModel.Location = New Point(575, y - 2)
        btnInitModel.Width = 100
        tabTrain.Controls.Add(btnInitModel)

        btnTrain.Text = "学習する"
        btnTrain.Location = New Point(685, y - 2)
        btnTrain.Width = 100
        btnTrain.BackColor = Color.LightGreen
        tabTrain.Controls.Add(btnTrain)

        lblLoss.Location = New Point(795, y + 2)
        lblLoss.AutoSize = True
        lblLoss.Text = "損失: —"
        lblLoss.Font = New Font("Meiryo UI", 10, FontStyle.Bold)
        tabTrain.Controls.Add(lblLoss)
        y += 34

        AddLabel(tabTrain, "損失の推移 (下がるほど「次の単語が当たる」ようになっている)", 10, y)
        y += 18
        pnlLoss.Location = New Point(10, y)
        pnlLoss.Size = New Size(520, 130)
        pnlLoss.BorderStyle = BorderStyle.FixedSingle
        pnlLoss.BackColor = Color.White
        tabTrain.Controls.Add(pnlLoss)

        txtLog.Location = New Point(560, y)
        txtLog.Size = New Size(470, 130)
        txtLog.Multiline = True
        txtLog.ScrollBars = ScrollBars.Vertical
        txtLog.ReadOnly = True
        txtLog.Font = New Font("Meiryo UI", 9)
        tabTrain.Controls.Add(txtLog)

        ' 起動時にサンプルを入れておく
        LoadSampleCorpus()
    End Sub

    Private Sub LoadSampleCorpus()
        Try
            Dim p = Path.Combine(Application.StartupPath, "sample_corpus.txt")
            If File.Exists(p) Then
                txtCorpus.Text = File.ReadAllText(p, Encoding.UTF8)
            Else
                txtCorpus.Text = "みかんは果物です。" & vbCrLf & "りんごは果物です。" & vbCrLf & "山は高いです。" & vbCrLf & "川は流れます。"
            End If
        Catch ex As Exception
            txtCorpus.Text = "みかんは果物です。" & vbCrLf & "りんごは果物です。"
        End Try
    End Sub

    Private Sub Log(msg As String)
        txtLog.AppendText(msg & vbCrLf)
    End Sub

    Private Sub btnLoadSample_Click(sender As Object, e As EventArgs) Handles btnLoadSample.Click
        LoadSampleCorpus()
        Log("サンプルコーパスを読み込みました。")
    End Sub

    Private Sub btnLoadCorpusFile_Click(sender As Object, e As EventArgs) Handles btnLoadCorpusFile.Click
        Using dlg As New OpenFileDialog()
            dlg.Filter = "テキスト (*.txt)|*.txt|すべてのファイル (*.*)|*.*"
            dlg.InitialDirectory = Application.StartupPath
            If dlg.ShowDialog() <> DialogResult.OK Then Return
            Try
                Dim corpusFile As String = dlg.FileName
                txtCorpus.Text = File.ReadAllText(corpusFile, Encoding.UTF8)
                Log("コーパスを読み込みました: " & Path.GetFileName(corpusFile))
            Catch ex As Exception
                MessageBox.Show("読み込めませんでした:" & Environment.NewLine & ex.Message,
                                "読み込みエラー", MessageBoxButtons.OK, MessageBoxIcon.Error)
            End Try
        End Using
    End Sub

    Private Sub btnBuildVocab_Click(sender As Object, e As EventArgs) Handles btnBuildVocab.Click
        If trainingRunning Then
            MessageBox.Show("学習中です。語彙を作り直すと学習中の窓が変わるので、終わるまで待ってください。",
                            "確認", MessageBoxButtons.OK, MessageBoxIcon.Information)
            Return
        End If
        tokenizer.Build(txtCorpus.Text, 40)
        corpusIds = tokenizer.EncodeCorpus(txtCorpus.Text)
        lblVocabInfo.Text = "語彙数: " & tokenizer.VocabSize & "  マージ: " & tokenizer.Merges.Count &
            "  トークン総数: " & corpusIds.Count
        lstVocab.BeginUpdate()
        lstVocab.Items.Clear()
        For i = 0 To tokenizer.VocabSize - 1
            lstVocab.Items.Add(i & " : " & tokenizer.TokenText(i))
        Next
        lstVocab.EndUpdate()
        Log("語彙を作りました。語彙数=" & tokenizer.VocabSize)
        For Each m In tokenizer.Merges.Take(15)
            Log("  マージ: '" & m.Item1 & "' + '" & m.Item2 & "' -> '" & m.Item1 & m.Item2 & "'")
        Next
        Log("  (マージ表の上ほど、コーパスでよく隣り合っていたペアです)")
        BuildWindows()
        RefreshTokenList()
        DoEncodeTest()
    End Sub

    Private Sub BuildWindows()
        windows.Clear()
        If model IsNot Nothing Then
            ' モデルが既にあれば、その Context に合わせ直す
        End If
        ' モデルがあればその文脈長、なければ画面で選んだ文脈長で窓を作る。
        Dim ctx = SelectedContext()
        If model IsNot Nothing Then ctx = model.Context
        If corpusIds.Count <= ctx Then Return
        Dim start = 0
        While start + ctx + 1 <= corpusIds.Count
            Dim w(ctx) As Integer
            For i = 0 To ctx
                w(i) = corpusIds(start + i)
            Next
            windows.Add(w)
            start += 8
        End While
        Log("学習窓: " & windows.Count & "個 (長さ " & (ctx + 1) & "、 stride 8)" &
            "  1エポック=約 " & StepsPerEpoch().ToString("F1") & "ステップ (バッチ8個)")
    End Sub

    ''' <summary>
    ''' エポックの考え方: 1ステップは窓を8個だけランダムに見る (バッチ8個)。
    ''' 1エポック = 窓を全部1回ずつ見ることなので、
    ''' 1エポックあたりのステップ数 = 窓の数 / 8。
    ''' 例: 窓17個なら約2.1ステップで1エポック、200ステップで約94エポック。
    ''' </summary>
    Private Function StepsPerEpoch() As Double
        If windows.Count = 0 Then Return 0.0
        Return windows.Count / 8.0
    End Function

    ''' <summary>画面で選んだ文脈長 (8/16/32)。選ばれていなければ 16。</summary>
    Private Function SelectedContext() As Integer
        Dim ctx = 16
        If cmbContext.SelectedItem IsNot Nothing Then
            Integer.TryParse(cmbContext.SelectedItem.ToString(), ctx)
        End If
        If ctx < 4 Then ctx = 4
        Return ctx
    End Function

    ''' <summary>今までの学習ステップ数をエポック数に換算して表示する。</summary>
    Private Function EpochsText() As String
        If model Is Nothing OrElse windows.Count = 0 Then Return ""
        Dim epochs = model.LossHistory.Count * 8.0 / windows.Count
        Return "約 " & epochs.ToString("F1") & " エポック"
    End Function

    Private Sub btnEncode_Click(sender As Object, e As EventArgs) Handles btnEncode.Click
        DoEncodeTest()
    End Sub

    Private Sub DoEncodeTest()
        If tokenizer.VocabSize = 0 Then
            txtEncodeResult.Text = "先に「語彙を作る」を押してください。"
            Return
        End If
        Dim ids = tokenizer.Encode(txtTokenTest.Text)
        Dim sb As New StringBuilder()
        sb.AppendLine("入力: " & txtTokenTest.Text)
        sb.AppendLine("トークン: " & String.Join(" | ", ids.Select(Function(id) tokenizer.TokenText(id))))
        sb.AppendLine("ID: " & String.Join(", ", ids))
        sb.AppendLine("復元: " & tokenizer.Decode(ids))
        txtEncodeResult.Text = sb.ToString()
    End Sub

    Private Sub btnInitModel_Click(sender As Object, e As EventArgs) Handles btnInitModel.Click
        If trainingRunning Then
            MessageBox.Show("学習中です。モデルを作り直すと学習中の重みが捨てられるので、終わるまで待ってください。",
                            "確認", MessageBoxButtons.OK, MessageBoxIcon.Information)
            Return
        End If
        If tokenizer.VocabSize = 0 Then
            MessageBox.Show("先に「語彙を作る」を押してください。", "確認", MessageBoxButtons.OK, MessageBoxIcon.Information)
            Return
        End If
        Dim d = Integer.Parse(cmbDim.SelectedItem.ToString())
        Dim ctx = SelectedContext()
        model = New TinyTransformer(tokenizer.VocabSize, d, ctx)
        BuildWindows()
        Dim totalParams = 0
        For Each p In model.AllParams
            totalParams += p.Data.Data.Length
        Next
        lblLoss.Text = "損失: — (未学習)"
        pnlLoss.Invalidate()
        pcaPoints = Nothing
        lastCache = Nothing
        Log("モデルを作りました。d=" & d & " 文脈=" & ctx & " (窓の長さ " & (ctx + 1) & ")" &
            " 語彙=" & tokenizer.VocabSize & " パラメータ数=" & totalParams.ToString("N0"))
        Log("  通常のパソコンなら、この規模はCPUだけで十分速いです。")
    End Sub

    Private Sub btnTrain_Click(sender As Object, e As EventArgs) Handles btnTrain.Click
        If trainingRunning Then
            MessageBox.Show("学習中です。終わるまで待ってください。終わったらもう一度押すと追加で学習できます。",
                            "確認", MessageBoxButtons.OK, MessageBoxIcon.Information)
            Return
        End If
        If model Is Nothing Then
            MessageBox.Show("先に「モデルを作る」を押してください。", "確認", MessageBoxButtons.OK, MessageBoxIcon.Information)
            Return
        End If
        If windows.Count = 0 Then
            MessageBox.Show("学習窓がありません。コーパスが短すぎるかもしれません。", "確認", MessageBoxButtons.OK, MessageBoxIcon.Information)
            Return
        End If
        Dim lr = 0.02
        Double.TryParse(txtLr.Text, lr)
        Dim steps = CInt(numSteps.Value)
        Dim mdl = model
        Dim wins = windows
        ' 画面を固めないため、学習は別スレッドで回す。
        ' 以前はこのループがUIスレッドで回り、長い学習で画面がフリーズしていた。
        trainingRunning = True
        btnTrain.Enabled = False
        btnTrain.Text = "学習中..."
        btnGenerate.Enabled = False
        btnInitModel.Enabled = False
        btnBuildVocab.Enabled = False
        Task.Run(Sub()
                     Try
                         For s = 1 To steps
                             ' ランダムに8窓選んで1更新
                             Dim batch As New List(Of Integer())()
                             For b = 0 To 7
                                 batch.Add(wins(rng.Next(wins.Count)))
                             Next
                             Dim loss = mdl.TrainBatch(batch, lr)
                             If s Mod 20 = 0 OrElse s = 1 Then
                                 UpdateLossUi(loss, mdl.LossHistory.Count)
                             End If
                         Next
                         Dim lastLoss = mdl.LossHistory(mdl.LossHistory.Count - 1)
                         SafeInvoke(Sub()
                                        Log("学習 " & steps & "ステップ完了。損失=" & lastLoss.ToString("F4") &
                                            "  困惑度 exp(損失)=" & Math.Exp(lastLoss).ToString("F2") &
                                            "  (" & EpochsText() & ")")
                                        Log("  損失が下がれば、次トークンの予測が当たるようになっています。")
                                        lblLoss.Text = "損失: " & lastLoss.ToString("F4") &
                                            "  (ステップ " & mdl.LossHistory.Count & ", " & EpochsText() & ")"
                                        pnlLoss.Invalidate()
                                        pcaPoints = Nothing
                                        FinishTraining()
                                    End Sub)
                     Catch ex As Exception
                         SafeInvoke(Sub()
                                        MessageBox.Show("学習中にエラーが発生しました。" & vbCrLf & ex.Message,
                                                        "エラー", MessageBoxButtons.OK, MessageBoxIcon.Error)
                                        FinishTraining()
                                    End Sub)
                     End Try
                 End Sub)
    End Sub

    ''' <summary>
    ''' 別スレッドからUIを触るときの安全な呼び出し。画面が閉じられていたら何もしない。
    ''' BeginInvoke なので、学習スレッドは画面の描画を待たずに進める。
    ''' </summary>
    Private Sub SafeInvoke(action As Action)
        If IsDisposed OrElse Not IsHandleCreated Then Return
        If InvokeRequired Then
            BeginInvoke(action)
        Else
            action()
        End If
    End Sub

    ''' <summary>学習の終了時にボタン類を元に戻す。UIスレッドから呼ぶこと。</summary>
    Private Sub FinishTraining()
        trainingRunning = False
        btnTrain.Enabled = True
        btnTrain.Text = "学習する"
        btnGenerate.Enabled = True
        btnInitModel.Enabled = True
        btnBuildVocab.Enabled = True
    End Sub

    ''' <summary>学習スレッドから損失の表示だけを更新する。</summary>
    Private Sub UpdateLossUi(loss As Double, stepsDone As Integer)
        SafeInvoke(Sub()
                       lblLoss.Text = "損失: " & loss.ToString("F4") &
                           "  (ステップ " & stepsDone & ", " & EpochsText() & ")"
                       pnlLoss.Invalidate()
                   End Sub)
    End Sub

    Private Sub pnlLoss_Paint(sender As Object, e As PaintEventArgs) Handles pnlLoss.Paint
        Dim g = e.Graphics
        g.Clear(Color.White)
        If model Is Nothing OrElse model.LossHistory.Count = 0 Then
            g.DrawString("まだ学習していません。「学習する」を押してください。",
                         New Font("Meiryo UI", 9), Brushes.Gray, 10, 10)
            Return
        End If
        ' 学習は別スレッドで LossHistory に追加していくので、
        ' 描画する前に配列へコピーする (列挙中の変更によるエラーを防ぐ)。
        Dim hist As Double()
        SyncLock model.LossHistory
            hist = model.LossHistory.ToArray()
        End SyncLock
        Dim maxLoss = 5.0
        For Each v In hist
            If v > maxLoss Then maxLoss = v
        Next
        Dim w = pnlLoss.Width - 20
        Dim h = pnlLoss.Height - 20
        ' 軸
        g.DrawLine(Pens.LightGray, 10, 10, 10, 10 + h)
        g.DrawLine(Pens.LightGray, 10, 10 + h, 10 + w, 10 + h)
        g.DrawString(maxLoss.ToString("F1"), New Font("Meiryo UI", 8), Brushes.Gray, 12, 8)
        g.DrawString("0", New Font("Meiryo UI", 8), Brushes.Gray, 12, 10 + h - 12)
        Dim pts As New List(Of PointF)()
        For i = 0 To hist.Length - 1
            Dim x = 10.0F + CSng(w * i / Math.Max(1, hist.Length - 1))
            Dim y = 10.0F + CSng(h * (1.0 - hist(i) / maxLoss))
            pts.Add(New PointF(x, y))
        Next
        If pts.Count >= 2 Then
            g.DrawLines(New Pen(Color.SteelBlue, 2), pts.ToArray())
        End If
        If pts.Count >= 1 Then
            Dim last = pts(pts.Count - 1)
            g.FillEllipse(Brushes.Red, last.X - 3, last.Y - 3, 6, 6)
        End If
    End Sub

    '================ タブ2 ================

    Private Sub BuildMapTab()
        Dim lbl1 As New Label() With {.Text = "埋め込みベクトルをPCAで2次元にした地図。近いほど「向きが近い」= 意味が近い。", .AutoSize = True, .Location = New Point(10, 8)}
        tabMap.Controls.Add(lbl1)
        lblMapInfo.Location = New Point(10, 30)
        lblMapInfo.AutoSize = True
        lblMapInfo.Text = "点をクリックすると、そのトークンの近所とベクトルの中身が出ます。"
        tabMap.Controls.Add(lblMapInfo)

        pnlMap.Location = New Point(10, 56)
        pnlMap.Size = New Size(620, 560)
        pnlMap.BorderStyle = BorderStyle.FixedSingle
        pnlMap.BackColor = Color.White
        tabMap.Controls.Add(pnlMap)

        btnRefreshMap.Text = "地図を更新する"
        btnRefreshMap.Location = New Point(650, 56)
        btnRefreshMap.Width = 130
        tabMap.Controls.Add(btnRefreshMap)

        Dim lbl2 As New Label() With {.Text = "トークン一覧 (選ぶと近所が出ます)", .AutoSize = True, .Location = New Point(650, 96)}
        tabMap.Controls.Add(lbl2)
        lstTokens.Location = New Point(650, 116)
        lstTokens.Size = New Size(200, 220)
        lstTokens.Font = New Font("Meiryo UI", 10)
        tabMap.Controls.Add(lstTokens)

        txtSimilar.Location = New Point(650, 346)
        txtSimilar.Size = New Size(380, 130)
        txtSimilar.Multiline = True
        txtSimilar.ScrollBars = ScrollBars.Vertical
        txtSimilar.ReadOnly = True
        txtSimilar.Font = New Font("Meiryo UI", 10)
        tabMap.Controls.Add(txtSimilar)

        Dim lbl3 As New Label() With {.Text = "選んだトークンのベクトル (32次元なら32本の棒。+が上、-が下)", .AutoSize = True, .Location = New Point(650, 486)}
        tabMap.Controls.Add(lbl3)
        pnlVector.Location = New Point(650, 506)
        pnlVector.Size = New Size(380, 110)
        pnlVector.BorderStyle = BorderStyle.FixedSingle
        pnlVector.BackColor = Color.White
        tabMap.Controls.Add(pnlVector)
        AddHandler pnlVector.Paint, AddressOf pnlVector_Paint
    End Sub

    Private Sub RefreshTokenList()
        lstTokens.BeginUpdate()
        lstTokens.Items.Clear()
        For i = 0 To tokenizer.VocabSize - 1
            lstTokens.Items.Add(i & " : " & tokenizer.TokenText(i))
        Next
        lstTokens.EndUpdate()
    End Sub

    Private Sub btnRefreshMap_Click(sender As Object, e As EventArgs) Handles btnRefreshMap.Click
        If model Is Nothing Then
            MessageBox.Show("先にモデルを作ってください。", "確認", MessageBoxButtons.OK, MessageBoxIcon.Information)
            Return
        End If
        pcaPoints = model.PcaProject()
        pnlMap.Invalidate()
        lblMapInfo.Text = "地図を更新しました。語彙 " & tokenizer.VocabSize & "個を2次元にしました。"
        If selectedTokenId >= 0 Then ShowSimilar(selectedTokenId)
    End Sub

    Private Sub lstTokens_SelectedIndexChanged(sender As Object, e As EventArgs) Handles lstTokens.SelectedIndexChanged
        If lstTokens.SelectedIndex < 0 Then Return
        selectedTokenId = lstTokens.SelectedIndex
        ShowSimilar(selectedTokenId)
        pnlMap.Invalidate()
        pnlVector.Invalidate()
    End Sub

    Private Sub ShowSimilar(id As Integer)
        If model Is Nothing Then Return
        Dim sb As New StringBuilder()
        sb.AppendLine("「" & tokenizer.TokenText(id) & "」に向きが近いトークン (コサイン類似度):")
        For Each st In model.TopSimilar(id, 6)
            sb.AppendLine("  " & tokenizer.TokenText(st.Id) & "  cos=" & st.Score.ToString("F3"))
        Next
        sb.AppendLine("")
        sb.AppendLine("cos が 1 に近いほど同じ向き。学習前はバラバラ、")
        sb.AppendLine("学習後は「みかん・りんご・ぶどう」が近くに集まるはずです。")
        txtSimilar.Text = sb.ToString()
    End Sub

    Private Sub pnlMap_Paint(sender As Object, e As PaintEventArgs) Handles pnlMap.Paint
        Dim g = e.Graphics
        g.Clear(Color.White)
        If model Is Nothing Then
            g.DrawString("モデルがありません。タブ1でモデルを作ってください。",
                         New Font("Meiryo UI", 9), Brushes.Gray, 10, 10)
            Return
        End If
        If pcaPoints Is Nothing Then
            g.DrawString("「地図を更新する」を押してください。",
                         New Font("Meiryo UI", 9), Brushes.Gray, 10, 10)
            Return
        End If
        Dim minX = Double.MaxValue
        Dim maxX = Double.MinValue
        Dim minY = Double.MaxValue
        Dim maxY = Double.MinValue
        For Each p In pcaPoints
            If p.X < minX Then minX = p.X
            If p.X > maxX Then maxX = p.X
            If p.Y < minY Then minY = p.Y
            If p.Y > maxY Then maxY = p.Y
        Next
        If maxX - minX < 0.0001 Then maxX = minX + 1
        If maxY - minY < 0.0001 Then maxY = minY + 1
        Dim w = pnlMap.Width - 80
        Dim h = pnlMap.Height - 40
        Dim font = New Font("Meiryo UI", 9)
        For Each p In pcaPoints
            Dim x = 40 + (p.X - minX) / (maxX - minX) * w
            Dim y = 20 + (1.0 - (p.Y - minY) / (maxY - minY)) * h
            Dim isSel = (p.Id = selectedTokenId)
            Dim brush As Brush = Brushes.SteelBlue
            If isSel Then brush = Brushes.Red
            g.FillEllipse(brush, CSng(x - 4), CSng(y - 4), 8, 8)
            If isSel Then
                g.DrawEllipse(New Pen(Color.Red, 2), CSng(x - 8), CSng(y - 8), 16, 16)
            End If
            ' 特殊トークンはラベルを出さない
            If p.Id >= 4 Then
                g.DrawString(tokenizer.TokenText(p.Id), font, Brushes.Black, CSng(x + 6), CSng(y - 7))
            End If
        Next
    End Sub

    Private Sub pnlMap_MouseClick(sender As Object, e As MouseEventArgs) Handles pnlMap.MouseClick
        If pcaPoints Is Nothing Then Return
        ' 一番近い点を探す (画面座標で再計算する簡易版: PCAの範囲で逆算)
        Dim minX = Double.MaxValue
        Dim maxX = Double.MinValue
        Dim minY = Double.MaxValue
        Dim maxY = Double.MinValue
        For Each p In pcaPoints
            If p.X < minX Then minX = p.X
            If p.X > maxX Then maxX = p.X
            If p.Y < minY Then minY = p.Y
            If p.Y > maxY Then maxY = p.Y
        Next
        If maxX - minX < 0.0001 Then maxX = minX + 1
        If maxY - minY < 0.0001 Then maxY = minY + 1
        Dim w = pnlMap.Width - 80
        Dim h = pnlMap.Height - 40
        Dim bestId = -1
        Dim bestDist = Double.MaxValue
        For Each p In pcaPoints
            Dim x = 40 + (p.X - minX) / (maxX - minX) * w
            Dim y = 20 + (1.0 - (p.Y - minY) / (maxY - minY)) * h
            Dim dist = (x - e.X) * (x - e.X) + (y - e.Y) * (y - e.Y)
            If dist < bestDist Then
                bestDist = dist
                bestId = p.Id
            End If
        Next
        If bestId >= 0 AndAlso bestDist < 900 Then
            selectedTokenId = bestId
            lstTokens.SelectedIndex = bestId
            ShowSimilar(bestId)
            pnlMap.Invalidate()
            pnlVector.Invalidate()
        End If
    End Sub

    Private Sub pnlVector_Paint(sender As Object, e As PaintEventArgs)
        Dim g = e.Graphics
        g.Clear(Color.White)
        If model Is Nothing OrElse selectedTokenId < 0 Then
            g.DrawString("トークンを選んでください。", New Font("Meiryo UI", 9), Brushes.Gray, 10, 10)
            Return
        End If
        Dim vec = model.EmbeddingRow(selectedTokenId)
        Dim maxAbs = 0.001
        For Each v In vec
            If Math.Abs(v) > maxAbs Then maxAbs = Math.Abs(v)
        Next
        Dim bw = CSng(pnlVector.Width / Math.Max(1, vec.Length))
        Dim midY = CSng(pnlVector.Height / 2)
        g.DrawLine(Pens.LightGray, 0, midY, pnlVector.Width, midY)
        For i = 0 To vec.Length - 1
            Dim hh = CSng(vec(i) / maxAbs * (pnlVector.Height / 2 - 4))
            Dim brush As Brush = If(vec(i) >= 0, Brushes.SteelBlue, Brushes.Orange)
            If hh >= 0 Then
                g.FillRectangle(brush, i * bw + 1, midY - hh, bw - 2, hh)
            Else
                g.FillRectangle(brush, i * bw + 1, midY, bw - 2, -hh)
            End If
        Next
        g.DrawString("「" & tokenizer.TokenText(selectedTokenId) & "」 d=" & vec.Length &
                     "  最大 |値|=" & maxAbs.ToString("F3"),
                     New Font("Meiryo UI", 8), Brushes.Gray, 4, 4)
    End Sub

    '================ タブ3 ================

    Private Sub BuildGenTab()
        Dim lbl1 As New Label() With {.Text = "プロンプト (例: みかんは)", .AutoSize = True, .Location = New Point(10, 10)}
        tabGen.Controls.Add(lbl1)
        txtPrompt.Location = New Point(10, 30)
        txtPrompt.Width = 300
        txtPrompt.Text = "みかんは"
        txtPrompt.Font = New Font("Meiryo UI", 11)
        tabGen.Controls.Add(txtPrompt)

        Dim lblT As New Label() With {.Text = "温度", .AutoSize = True, .Location = New Point(330, 34)}
        tabGen.Controls.Add(lblT)
        numTemp.Location = New Point(370, 30)
        numTemp.Width = 60
        numTemp.DecimalPlaces = 2
        numTemp.Minimum = 0.1D
        numTemp.Maximum = 2.0D
        numTemp.Increment = 0.1D
        numTemp.Value = 0.8D
        tabGen.Controls.Add(numTemp)

        Dim lblM As New Label() With {.Text = "生成する数", .AutoSize = True, .Location = New Point(450, 34)}
        tabGen.Controls.Add(lblM)
        numMaxNew.Location = New Point(530, 30)
        numMaxNew.Width = 60
        numMaxNew.Minimum = 1
        numMaxNew.Maximum = 40
        numMaxNew.Value = 12
        tabGen.Controls.Add(numMaxNew)

        chkGreedy.Text = "一番確率が高いものだけ選ぶ (貪欲)"
        chkGreedy.Location = New Point(610, 32)
        chkGreedy.AutoSize = True
        tabGen.Controls.Add(chkGreedy)

        btnGenerate.Text = "生成する"
        btnGenerate.Location = New Point(880, 28)
        btnGenerate.Width = 120
        btnGenerate.BackColor = Color.LightGreen
        tabGen.Controls.Add(btnGenerate)

        txtGenerated.Location = New Point(10, 64)
        txtGenerated.Size = New Size(990, 60)
        txtGenerated.Multiline = True
        txtGenerated.ReadOnly = True
        txtGenerated.Font = New Font("Meiryo UI", 12)
        tabGen.Controls.Add(txtGenerated)

        Dim lbl2 As New Label() With {.Text = "1ステップずつ: 選ばれたトークンと、そのときの上位5候補 (確率)", .AutoSize = True, .Location = New Point(10, 134)}
        tabGen.Controls.Add(lbl2)
        lstSteps.Location = New Point(10, 154)
        lstSteps.Size = New Size(520, 220)
        lstSteps.Font = New Font("Meiryo UI", 10)
        tabGen.Controls.Add(lstSteps)

        Dim lbl3 As New Label() With {.Text = "注意 (アテンション) — 最後の生成の、ある位置が過去のどこを見たか", .AutoSize = True, .Location = New Point(550, 134)}
        tabGen.Controls.Add(lbl3)
        Dim lblH As New Label() With {.Text = "ヘッド", .AutoSize = True, .Location = New Point(550, 158)}
        tabGen.Controls.Add(lblH)
        cmbHead.Location = New Point(600, 154)
        cmbHead.Width = 70
        cmbHead.DropDownStyle = ComboBoxStyle.DropDownList
        cmbHead.Items.AddRange({"0", "1"})
        cmbHead.SelectedIndex = 0
        tabGen.Controls.Add(cmbHead)
        AddHandler cmbHead.SelectedIndexChanged, AddressOf cmbHead_Changed
        lblAttnInfo.Location = New Point(680, 158)
        lblAttnInfo.AutoSize = True
        lblAttnInfo.Text = ""
        tabGen.Controls.Add(lblAttnInfo)

        pnlAttn.Location = New Point(550, 182)
        pnlAttn.Size = New Size(450, 300)
        pnlAttn.BorderStyle = BorderStyle.FixedSingle
        pnlAttn.BackColor = Color.White
        tabGen.Controls.Add(pnlAttn)

        Dim lblNote As New Label() With {
            .Text = "注意の見方: 行=今の位置、列=過去の位置。色が濃いほど強く見ている。未来 (右上) はマスクで見えません。",
            .AutoSize = True, .Location = New Point(10, 390)}
        tabGen.Controls.Add(lblNote)
    End Sub

    Private Sub cmbHead_Changed(sender As Object, e As EventArgs)
        pnlAttn.Invalidate()
    End Sub

    Private Sub btnGenerate_Click(sender As Object, e As EventArgs) Handles btnGenerate.Click
        If trainingRunning Then
            MessageBox.Show("学習中です。生成は終わるまで待ってください。",
                            "確認", MessageBoxButtons.OK, MessageBoxIcon.Information)
            Return
        End If
        If model Is Nothing Then
            MessageBox.Show("先にモデルを作って学習してください。", "確認", MessageBoxButtons.OK, MessageBoxIcon.Information)
            Return
        End If
        If tokenizer.VocabSize = 0 Then Return
        Dim promptIds = tokenizer.Encode(txtPrompt.Text)
        If promptIds.Count = 0 Then
            MessageBox.Show("プロンプトを入れてください。", "確認", MessageBoxButtons.OK, MessageBoxIcon.Information)
            Return
        End If
        Dim steps As List(Of GenerationStep) = Nothing
        Dim temp = CDbl(numTemp.Value)
        Dim maxNew = CInt(numMaxNew.Value)
        Dim allIds = model.Generate(promptIds, maxNew, temp, chkGreedy.Checked, steps)
        lastSteps = steps
        lastGeneratedIds = allIds
        txtGenerated.Text = tokenizer.Decode(allIds)

        lstSteps.BeginUpdate()
        lstSteps.Items.Clear()
        For i = 0 To steps.Count - 1
            Dim st = steps(i)
            Dim tops = String.Join(", ", st.Top5.Select(Function(tp) tokenizer.TokenText(tp.Id) & " " & tp.Prob.ToString("P0")))
            lstSteps.Items.Add("step " & (i + 1) & ": '" & tokenizer.TokenText(st.ChosenId) & "'  <- " & tops)
        Next
        lstSteps.EndUpdate()

        ' 注意表示用に、生成済み全体で forward し直す
        Dim take = Math.Min(model.Context, allIds.Count)
        Dim input(take - 1) As Integer
        For i = 0 To take - 1
            input(i) = allIds(allIds.Count - take + i)
        Next
        lastCache = model.Forward(input, Nothing)
        lblAttnInfo.Text = "文脈: " & String.Join(" ", input.Select(Function(id) tokenizer.TokenText(id)))
        pnlAttn.Invalidate()
        Log("生成: '" & txtPrompt.Text & "' -> '" & txtGenerated.Text & "'")
    End Sub

    Private Sub pnlAttn_Paint(sender As Object, e As PaintEventArgs) Handles pnlAttn.Paint
        Dim g = e.Graphics
        g.Clear(Color.White)
        If lastCache Is Nothing OrElse lastCache.AttnHeads.Count = 0 Then
            g.DrawString("まだ生成していません。「生成する」を押してください。",
                         New Font("Meiryo UI", 9), Brushes.Gray, 10, 10)
            Return
        End If
        Dim head = cmbHead.SelectedIndex
        If head < 0 Then head = 0
        If head >= lastCache.AttnHeads.Count Then head = 0
        Dim attn = lastCache.AttnHeads(head)
        Dim t = attn.Rows
        Dim cellW = CSng((pnlAttn.Width - 60) / Math.Max(1, t))
        Dim cellH = CSng((pnlAttn.Height - 40) / Math.Max(1, t))
        Dim font = New Font("Meiryo UI", 8)
        For i = 0 To t - 1
            For j = 0 To t - 1
                Dim wgt = attn.Data(i * attn.Cols + j)
                Dim alpha = CInt(wgt * 255)
                If alpha < 0 Then alpha = 0
                If alpha > 255 Then alpha = 255
                Using br As New SolidBrush(Color.FromArgb(alpha, 70, 130, 180))
                    g.FillRectangle(br, 50 + j * cellW, 30 + i * cellH, cellW - 1, cellH - 1)
                End Using
            Next
            ' 行ラベル = その位置のトークン
            Dim tok = ""
            If i < lastCache.Ids.Length Then tok = tokenizer.TokenText(lastCache.Ids(i))
            g.DrawString(tok, font, Brushes.Black, 4, 30 + i * cellH + 2)
        Next
        For j = 0 To t - 1
            Dim tok = ""
            If j < lastCache.Ids.Length Then tok = tokenizer.TokenText(lastCache.Ids(j))
            g.DrawString(tok, font, Brushes.Black, 50 + j * cellW + 2, 10)
        Next
    End Sub

    '================ タブ4 ================

    Private Sub BuildNumsTab()
        Dim lbl1 As New Label() With {.Text = "数値そのものを見るタブ。ベクトルは「向き」だけでなく、中身の数値も見られます。", .AutoSize = True, .Location = New Point(10, 10)}
        tabNums.Controls.Add(lbl1)
        cmbInspect.Location = New Point(10, 36)
        cmbInspect.Width = 320
        cmbInspect.DropDownStyle = ComboBoxStyle.DropDownList
        cmbInspect.Items.AddRange({
            "選んだトークンの埋め込みベクトル (全次元の数値)",
            "最後の生成の最終位置ロジット上位10",
            "モデルの重み一覧 (形と大きさ)",
            "学習の考え方メモ"})
        cmbInspect.SelectedIndex = 0
        tabNums.Controls.Add(cmbInspect)
        btnInspect.Text = "表示する"
        btnInspect.Location = New Point(340, 34)
        btnInspect.Width = 100
        tabNums.Controls.Add(btnInspect)
        txtInspect.Location = New Point(10, 66)
        txtInspect.Size = New Size(990, 560)
        txtInspect.Multiline = True
        txtInspect.ScrollBars = ScrollBars.Both
        txtInspect.ReadOnly = True
        txtInspect.Font = New Font("Consolas", 10)
        txtInspect.WordWrap = False
        tabNums.Controls.Add(txtInspect)
    End Sub

    Private Sub btnInspect_Click(sender As Object, e As EventArgs) Handles btnInspect.Click
        Dim sb As New StringBuilder()
        Dim mode = cmbInspect.SelectedIndex
        If mode = 0 Then
            If model Is Nothing OrElse selectedTokenId < 0 Then
                sb.AppendLine("タブ2でトークンを選んでから表示してください。")
                sb.AppendLine("選ばれていない場合は、まずタブ2のトークン一覧で1つ選んでください。")
            Else
                Dim vec = model.EmbeddingRow(selectedTokenId)
                sb.AppendLine("トークン '" & tokenizer.TokenText(selectedTokenId) & "' (id=" & selectedTokenId & ") の埋め込みベクトル d=" & vec.Length)
                sb.AppendLine("ノルム (長さ) = " & TensorOps.Norm(vec).ToString("F4"))
                For i = 0 To vec.Length - 1
                    sb.AppendLine("  [" & i.ToString("D2") & "] " & vec(i).ToString("F4"))
                Next
                sb.AppendLine("")
                sb.AppendLine("学習前は乱数、学習後は似た意味のトークンと似た並びになります。")
                sb.AppendLine("タブ2の棒グラフと見比べてください。")
            End If
        ElseIf mode = 1 Then
            If lastCache Is Nothing Then
                sb.AppendLine("まだ生成していません。タブ3で生成してください。")
            Else
                Dim last = lastCache.T - 1
                Dim logits(lastCache.Logits.Cols - 1) As Double
                For j = 0 To logits.Length - 1
                    logits(j) = lastCache.Logits.Data(last * lastCache.Logits.Cols + j)
                Next
                Dim order = Enumerable.Range(0, logits.Length).OrderByDescending(Function(j) logits(j)).Take(10).ToList()
                sb.AppendLine("最終位置のロジット上位10 (logit = h・E[v]、大きいほど選ばれやすい)")
                For Each j In order
                    Dim p = lastCache.Probs.Data(last * lastCache.Logits.Cols + j)
                    sb.AppendLine("  " & tokenizer.TokenText(j) & "  logit=" & logits(j).ToString("F3") & "  prob=" & p.ToString("P2"))
                Next
                sb.AppendLine("")
                sb.AppendLine("logit は「隠れベクトル h」と「そのトークンの埋め込み E[v]」の内積です。")
                sb.AppendLine("向きが近い (cos が大きい) ほど、また長さが大きいほど logit が大きくなります。")
            End If
        ElseIf mode = 2 Then
            If model Is Nothing Then
                sb.AppendLine("モデルがありません。")
            Else
                sb.AppendLine("重み一覧 (形 Rows x Cols / 大きさ = 平均 |値|):")
                Dim names = {"Emb", "Pos", "Wq", "Wk", "Wv", "Wo", "W1", "W2"}
                Dim ps = {model.Emb, model.Pos, model.Wq, model.Wk, model.Wv, model.Wo, model.W1, model.W2}
                For k = 0 To names.Length - 1
                    Dim p = ps(k)
                    Dim meanAbs = 0.0
                    For Each v In p.Data.Data
                        meanAbs += Math.Abs(v)
                    Next
                    meanAbs /= p.Data.Data.Length
                    sb.AppendLine("  " & names(k) & ": " & p.Data.Rows & " x " & p.Data.Cols &
                                  "  mean|w|=" & meanAbs.ToString("F4"))
                Next
            End If
        Else
            sb.AppendLine("学習の考え方メモ")
            sb.AppendLine("--------------")
            sb.AppendLine("1. トークン化: 文をサブワードに分けて ID にする (タブ1)。")
            sb.AppendLine("2. 学習: 「次のトークンを当てる」だけを繰り返す。")
            sb.AppendLine("   損失 = -log P(正解)。当たるほど損失は下がる。")
            sb.AppendLine("3. ベクトル: 埋め込みは乱数から始まり、")
            sb.AppendLine("   同じ文脈に出るトークン同士が近くに寄っていく。")
            sb.AppendLine("   「みかん・りんご -> 果物」は、1つの軸ではなく")
            sb.AppendLine("   32次元全体の向きの近さ (コサイン類似度) として現れる。")
            sb.AppendLine("4. 生成: h と各トークンの埋め込みの内積がロジットになり、")
            sb.AppendLine("   softmax で確率にして、そこから1つ選んで繰り返す。")
            sb.AppendLine("5. 4096 / 65536 次元にしても、仕組みは同じ。")
            sb.AppendLine("   変わるのは「覚えられる文脈の細かさ」と計算量。")
            sb.AppendLine("   しゃべるようになるのは次元だけではなく、")
            sb.AppendLine("   データ量・語彙・層の深さ・学習ステップの総量で決まる。")
            sb.AppendLine("   このツールで d=16 / 32 / 64 を比べると、その感覚がつかめる。")
        End If
        txtInspect.Text = sb.ToString()
    End Sub

    '================ タブ5: モデルの保存・比較 ================

    Private Sub BuildModelsTab()
        Dim lbl1 As New Label() With {.Text = "今のモデルに名前を付けて保存する。重みだけでなく語彙・コーパス・損失の履歴も一緒に .tlm ファイルに保存されます。", .AutoSize = True, .Location = New Point(10, 10)}
        tabModels.Controls.Add(lbl1)

        Dim lblName As New Label() With {.Text = "モデル名", .AutoSize = True, .Location = New Point(10, 36)}
        tabModels.Controls.Add(lblName)
        txtModelName.Location = New Point(80, 32)
        txtModelName.Width = 260
        txtModelName.Text = "model-1"
        tabModels.Controls.Add(txtModelName)

        btnSaveModel.Text = "このモデルを保存する"
        btnSaveModel.Location = New Point(350, 30)
        btnSaveModel.Width = 160
        btnSaveModel.BackColor = Color.LightGreen
        tabModels.Controls.Add(btnSaveModel)

        btnLoadModelFile.Text = "ファイルから読み込む..."
        btnLoadModelFile.Location = New Point(520, 30)
        btnLoadModelFile.Width = 160
        tabModels.Controls.Add(btnLoadModelFile)

        btnRefreshLibrary.Text = "一覧を更新"
        btnRefreshLibrary.Location = New Point(690, 30)
        btnRefreshLibrary.Width = 100
        tabModels.Controls.Add(btnRefreshLibrary)

        Dim lbl2 As New Label() With {.Text = "保存したモデル (ダブルクリックでも読み込めます。複数選んで「比較する」もできます)", .AutoSize = True, .Location = New Point(10, 66)}
        tabModels.Controls.Add(lbl2)
        lstModels.Location = New Point(10, 86)
        lstModels.Size = New Size(780, 150)
        lstModels.Font = New Font("Meiryo UI", 10)
        lstModels.SelectionMode = SelectionMode.MultiExtended
        tabModels.Controls.Add(lstModels)

        btnLoadSelected.Text = "選択したモデルを読み込む"
        btnLoadSelected.Location = New Point(800, 86)
        btnLoadSelected.Width = 200
        tabModels.Controls.Add(btnLoadSelected)

        btnDeleteModel.Text = "選択したモデルを削除する"
        btnDeleteModel.Location = New Point(800, 122)
        btnDeleteModel.Width = 200
        tabModels.Controls.Add(btnDeleteModel)

        lblModelInfo.Location = New Point(10, 242)
        lblModelInfo.AutoSize = True
        lblModelInfo.Text = "保存先: exe と同じ場所の models フォルダ"
        tabModels.Controls.Add(lblModelInfo)

        Dim lbl3 As New Label() With {.Text = "モデル同士の比較 — 同じトークンの近所と、同じプロンプトの続きを並べます", .AutoSize = True, .Location = New Point(10, 272), .Font = New Font("Meiryo UI", 10, FontStyle.Bold)}
        tabModels.Controls.Add(lbl3)

        Dim lblTok As New Label() With {.Text = "比べるトークン", .AutoSize = True, .Location = New Point(10, 302)}
        tabModels.Controls.Add(lblTok)
        txtCompareToken.Location = New Point(110, 298)
        txtCompareToken.Width = 140
        txtCompareToken.Text = "みかん"
        tabModels.Controls.Add(txtCompareToken)

        Dim lblPr As New Label() With {.Text = "プロンプト", .AutoSize = True, .Location = New Point(270, 302)}
        tabModels.Controls.Add(lblPr)
        txtComparePrompt.Location = New Point(340, 298)
        txtComparePrompt.Width = 200
        txtComparePrompt.Text = "みかんは"
        tabModels.Controls.Add(txtComparePrompt)

        btnCompare.Text = "比較する"
        btnCompare.Location = New Point(560, 296)
        btnCompare.Width = 120
        btnCompare.BackColor = Color.LightBlue
        tabModels.Controls.Add(btnCompare)

        Dim lblNote As New Label() With {.Text = "何も選ばなければ一覧の全モデル、選べば選んだモデルだけを比べます。", .AutoSize = True, .Location = New Point(690, 300)}
        tabModels.Controls.Add(lblNote)

        txtCompareResult.Location = New Point(10, 330)
        txtCompareResult.Size = New Size(990, 290)
        txtCompareResult.Multiline = True
        txtCompareResult.ScrollBars = ScrollBars.Vertical
        txtCompareResult.ReadOnly = True
        txtCompareResult.Font = New Font("Meiryo UI", 10)
        tabModels.Controls.Add(txtCompareResult)

        RefreshModelLibrary()
    End Sub

    Private Sub tabMain_SelectedIndexChanged(sender As Object, e As EventArgs) Handles tabMain.SelectedIndexChanged
        If tabMain.SelectedTab Is tabModels Then RefreshModelLibrary()
    End Sub

    ''' <summary>models フォルダを読み直して一覧表示する。壊れたファイルは注記だけ出す。</summary>
    Private Sub RefreshModelLibrary()
        modelLibraryPaths = ModelStore.ListFiles()
        lstModels.BeginUpdate()
        lstModels.Items.Clear()
        ' 注意: ループ変数を path にすると System.IO.Path が隠れて
        ' Path.GetFileName がコンパイルエラーになる (VB は大文字・小文字を区別しない)。
        For Each filePath In modelLibraryPaths
            Dim line = Path.GetFileName(filePath)
            Try
                Dim b = ModelStore.Load(filePath)
                Dim lastLoss = Double.NaN
                If b.Model.LossHistory.Count > 0 Then
                    lastLoss = b.Model.LossHistory(b.Model.LossHistory.Count - 1)
                End If
                line = b.Name & "  (d=" & b.Model.DimSize &
                    ", 語彙=" & b.Model.VocabSize &
                    ", " & b.Model.LossHistory.Count & "歩" &
                    ", 損失=" & If(Double.IsNaN(lastLoss), "—", lastLoss.ToString("F3")) &
                    ", " & b.CreatedAt.ToString("yyyy/MM/dd HH:mm") & ")"
            Catch ex As Exception
                line &= "  (読み込めません: " & ex.Message & ")"
            End Try
            lstModels.Items.Add(line)
        Next
        lstModels.EndUpdate()
        lblModelInfo.Text = "保存先: " & ModelStore.ModelsFolder() & "  (" & modelLibraryPaths.Count & "個)"
    End Sub

    Private Sub btnRefreshLibrary_Click(sender As Object, e As EventArgs) Handles btnRefreshLibrary.Click
        RefreshModelLibrary()
    End Sub

    Private Sub btnSaveModel_Click(sender As Object, e As EventArgs) Handles btnSaveModel.Click
        If trainingRunning Then
            MessageBox.Show("学習中です。保存は終わるまで待ってください。",
                            "確認", MessageBoxButtons.OK, MessageBoxIcon.Information)
            Return
        End If
        If model Is Nothing Then
            MessageBox.Show("保存するモデルがありません。先にタブ1でモデルを作って学習してください。",
                            "確認", MessageBoxButtons.OK, MessageBoxIcon.Information)
            Return
        End If
        Dim name = ModelStore.SafeFileName(txtModelName.Text)
        Dim savePath = Path.Combine(ModelStore.ModelsFolder(), name & ModelStore.EXTENSION)
        If File.Exists(savePath) Then
            If MessageBox.Show("'" & name & "' は既にあります。上書きしますか?",
                               "確認", MessageBoxButtons.YesNo, MessageBoxIcon.Question) <> DialogResult.Yes Then Return
        End If
        Try
            ModelStore.Save(savePath, txtModelName.Text.Trim(), tokenizer, model, txtCorpus.Text)
            Log("モデルを保存しました: " & name & " (" & savePath & ")")
            RefreshModelLibrary()
            MessageBox.Show("保存しました: " & name, "保存", MessageBoxButtons.OK, MessageBoxIcon.Information)
        Catch ex As Exception
            MessageBox.Show("保存できませんでした:" & Environment.NewLine & ex.Message,
                            "保存エラー", MessageBoxButtons.OK, MessageBoxIcon.Error)
        End Try
    End Sub

    Private Sub btnLoadModelFile_Click(sender As Object, e As EventArgs) Handles btnLoadModelFile.Click
        Using dlg As New OpenFileDialog()
            dlg.Filter = "TinyLLM モデル (*.tlm)|*.tlm|すべてのファイル (*.*)|*.*"
            dlg.InitialDirectory = ModelStore.ModelsFolder()
            If dlg.ShowDialog() <> DialogResult.OK Then Return
            LoadModelFromFile(dlg.FileName)
        End Using
    End Sub

    Private Sub btnLoadSelected_Click(sender As Object, e As EventArgs) Handles btnLoadSelected.Click
        If lstModels.SelectedIndex < 0 Then
            MessageBox.Show("一覧から読み込むモデルを選んでください。", "確認", MessageBoxButtons.OK, MessageBoxIcon.Information)
            Return
        End If
        LoadModelFromFile(modelLibraryPaths(lstModels.SelectedIndex))
    End Sub

    Private Sub lstModels_DoubleClick(sender As Object, e As EventArgs) Handles lstModels.DoubleClick
        If lstModels.SelectedIndex < 0 Then Return
        LoadModelFromFile(modelLibraryPaths(lstModels.SelectedIndex))
    End Sub

    Private Sub LoadModelFromFile(filePath As String)
        Try
            Dim b = ModelStore.Load(filePath)
            ApplyBundle(b)
            Log("モデルを読み込みました: " & b.Name & " (" & filePath & ")")
            MessageBox.Show("読み込みました: " & b.Name & vbCrLf &
                            "d=" & b.Model.DimSize & "  語彙=" & b.Model.VocabSize &
                            "  学習ステップ=" & b.Model.LossHistory.Count,
                            "読み込み", MessageBoxButtons.OK, MessageBoxIcon.Information)
        Catch ex As Exception
            MessageBox.Show("読み込めませんでした:" & Environment.NewLine & ex.Message,
                            "読み込みエラー", MessageBoxButtons.OK, MessageBoxIcon.Error)
        End Try
    End Sub

    ''' <summary>
    ''' 読み込んだモデルを今の作業状態に置き換える。
    ''' トークナイザ・コーパス・損失履歴も一緒に戻すので、
    ''' そのままタブ2の地図やタブ3の生成で比べられる。
    ''' </summary>
    Private Sub ApplyBundle(b As ModelBundle)
        If trainingRunning Then
            MessageBox.Show("学習中です。モデルの読み込みは終わるまで待ってください。",
                            "確認", MessageBoxButtons.OK, MessageBoxIcon.Information)
            Return
        End If
        tokenizer = b.Tokenizer
        model = b.Model
        txtCorpus.Text = b.CorpusText
        corpusIds = tokenizer.EncodeCorpus(b.CorpusText)
        BuildWindows()
        lblVocabInfo.Text = "語彙数: " & tokenizer.VocabSize & "  マージ: " & tokenizer.Merges.Count &
            "  トークン総数: " & corpusIds.Count
        lstVocab.BeginUpdate()
        lstVocab.Items.Clear()
        For i = 0 To tokenizer.VocabSize - 1
            lstVocab.Items.Add(i & " : " & tokenizer.TokenText(i))
        Next
        lstVocab.EndUpdate()
        RefreshTokenList()
        selectedTokenId = -1
        pcaPoints = Nothing
        lastCache = Nothing
        lastSteps = Nothing
        If model.LossHistory.Count > 0 Then
            Dim lastLoss = model.LossHistory(model.LossHistory.Count - 1)
            lblLoss.Text = "損失: " & lastLoss.ToString("F4") &
                "  (ステップ " & model.LossHistory.Count & ", " & EpochsText() & ")"
        Else
            lblLoss.Text = "損失: — (未学習)"
        End If
        pnlLoss.Invalidate()
        pnlMap.Invalidate()
        txtModelName.Text = b.Name
    End Sub

    Private Sub btnDeleteModel_Click(sender As Object, e As EventArgs) Handles btnDeleteModel.Click
        If lstModels.SelectedIndex < 0 Then
            MessageBox.Show("一覧から削除するモデルを選んでください。", "確認", MessageBoxButtons.OK, MessageBoxIcon.Information)
            Return
        End If
        Dim delPath = modelLibraryPaths(lstModels.SelectedIndex)
        If MessageBox.Show("削除しますか? " & Path.GetFileName(delPath),
                           "確認", MessageBoxButtons.YesNo, MessageBoxIcon.Question) <> DialogResult.Yes Then Return
        Try
            File.Delete(delPath)
            RefreshModelLibrary()
            Log("モデルを削除しました: " & Path.GetFileName(delPath))
        Catch ex As Exception
            MessageBox.Show("削除できませんでした:" & Environment.NewLine & ex.Message,
                            "削除エラー", MessageBoxButtons.OK, MessageBoxIcon.Error)
        End Try
    End Sub

    Private Sub btnCompare_Click(sender As Object, e As EventArgs) Handles btnCompare.Click
        Dim targets As New List(Of String)()
        If lstModels.SelectedIndices.Count > 0 Then
            For Each idx As Integer In lstModels.SelectedIndices
                targets.Add(modelLibraryPaths(idx))
            Next
        Else
            targets.AddRange(modelLibraryPaths)
        End If
        If targets.Count = 0 Then
            MessageBox.Show("比べるモデルがありません。先にモデルを保存してください。",
                            "確認", MessageBoxButtons.OK, MessageBoxIcon.Information)
            Return
        End If
        Dim tokenText = txtCompareToken.Text.Trim()
        Dim promptText = txtComparePrompt.Text.Trim()
        Dim sb As New StringBuilder()
        sb.AppendLine("モデル比較: トークン '" & tokenText & "' の近所 / プロンプト '" & promptText & "' の続き")
        sb.AppendLine(New String("-"c, 70))
        For Each filePath In targets
            Try
                Dim b = ModelStore.Load(filePath)
                sb.AppendLine("■ " & b.Name & "  (d=" & b.Model.DimSize &
                              ", 語彙=" & b.Model.VocabSize &
                              ", " & b.Model.LossHistory.Count & "歩" &
                              If(b.Model.LossHistory.Count > 0,
                                 ", 損失=" & b.Model.LossHistory(b.Model.LossHistory.Count - 1).ToString("F3"), "") &
                              ", " & b.CreatedAt.ToString("yyyy/MM/dd HH:mm") & ")")
                ' 同じトークンの近所 (そのモデルの語彙で探す)
                Dim tokenId = -1
                If b.Tokenizer.IdOf.ContainsKey(tokenText) Then
                    tokenId = b.Tokenizer.IdOf(tokenText)
                Else
                    Dim enc = b.Tokenizer.Encode(tokenText)
                    If enc.Count > 0 Then tokenId = enc(0)
                End If
                If tokenId < 0 Then
                    sb.AppendLine("  '" & tokenText & "' はこのモデルの語彙にありません。")
                Else
                    Dim sims = b.Model.TopSimilar(tokenId, 5)
                    Dim parts As New List(Of String)()
                    For Each st In sims
                        parts.Add(b.Tokenizer.TokenText(st.Id) & " " & st.Score.ToString("F2"))
                    Next
                    sb.AppendLine("  '" & tokenText & "' の近所: " & String.Join(", ", parts))
                End If
                ' 同じプロンプトの続き (貪欲法で12トークン)
                If promptText <> "" Then
                    Dim promptIds = b.Tokenizer.Encode(promptText)
                    If promptIds.Count > 0 Then
                        Dim steps As List(Of GenerationStep) = Nothing
                        Dim allIds = b.Model.Generate(promptIds, 12, 0.8, True, steps)
                        sb.AppendLine("  生成: " & b.Tokenizer.Decode(allIds))
                    Else
                        sb.AppendLine("  生成: プロンプトがこのモデルの語彙にありません。")
                    End If
                End If
            Catch ex As Exception
                sb.AppendLine("■ " & Path.GetFileName(filePath) & "  (読み込めません: " & ex.Message & ")")
            End Try
            sb.AppendLine("")
        Next
        sb.AppendLine("見方: 近所がモデルごとに違えば、学習した内容の違いがベクトルに出ています。")
        sb.AppendLine("生成の続きが違えば、同じプロンプトでも学んだパターンの違いが出ています。")
        txtCompareResult.Text = sb.ToString()
        Log("モデルを比較しました: " & targets.Count & "個")
    End Sub

    Protected Overrides Sub OnFormClosing(e As FormClosingEventArgs)
        MyBase.OnFormClosing(e)
    End Sub
End Class
