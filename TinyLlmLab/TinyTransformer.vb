Imports System
Imports System.Collections.Generic
Imports System.Linq

''' <summary>1ステップの生成で見せたいもの: 選ばれたトークンと、そのときの上位候補。</summary>
Public Class TopPrediction
    Public Id As Integer
    Public Prob As Double
End Class

Public Class GenerationStep
    Public ChosenId As Integer
    Public Top5 As New List(Of TopPrediction)()
    ' そのステップでモデルが見ていた文脈 (入力トークンID列)
    Public ContextIds As New List(Of Integer)()
End Class

Public Class SimilarToken
    Public Id As Integer
    Public Score As Double
End Class

Public Class PcaPoint
    Public Id As Integer
    Public X As Double
    Public Y As Double
End Class

''' <summary>forward で覚えておく中間結果。backward はこれだけを見て勾配を計算する。</summary>
Public Class ForwardCache
    Public Ids As Integer()
    Public Targets As Integer()
    Public T As Integer
    Public X0 As Tensor
    Public A As Tensor
    Public Ln1Cache As LNCache
    Public Q As Tensor
    Public K As Tensor
    Public V As Tensor
    Public AttnHeads As New List(Of Tensor)()   ' head ごと [T,T]
    Public QHeads As New List(Of Tensor)()
    Public KHeads As New List(Of Tensor)()
    Public VHeads As New List(Of Tensor)()
    Public AttnConcat As Tensor
    Public AttnOut As Tensor
    Public X1 As Tensor
    Public B As Tensor
    Public Ln2Cache As LNCache
    Public HiddenPre As Tensor
    Public Hidden As Tensor
    Public MlpOut As Tensor
    Public X2 As Tensor
    Public H As Tensor
    Public LnFCache As LNCache
    Public Logits As Tensor
    Public Probs As Tensor
End Class

''' <summary>
''' 極小 Transformer (1層・2ヘッド)。全部手書きの順伝播 + 逆伝播。
''' 構成: 埋め込み (トークン+位置) -> LN -> 自己注意 (因果マスク) -> 残差
'''       -> LN -> MLP (tanh) -> 残差 -> 最終LN -> LMヘッド (埋め込みと重み共有)
''' tanh は本物の LLM の GELU / SiLU の代わり。微分が 1-tanh^2 と簡単で、
''' 「非線形がないと何も学べない」ことを見るには十分。
''' LMヘッドを埋め込みと共有しているので、「次の単語」は
''' 隠れベクトル h と各トークンの埋め込みベクトル E[v] の内積で決まる。
''' つまりユーザーの言う「ベクトルの向きを見て次を取り出す」は、ここでは
''' 内積 = ノルム x ノルム x cos(向きの近さ) として、文字どおり現れる。
''' </summary>
Public Class TinyTransformer
    Public VocabSize As Integer
    Public DimSize As Integer
    Public NumHeads As Integer = 2
    Public HeadDim As Integer
    Public Context As Integer = 16
    Public HiddenDim As Integer

    Public Rng As New Random(42)
    Public AdamStep As Integer = 0
    Public LossHistory As New List(Of Double)()

    Public Emb As Param
    Public Pos As Param
    Public Wq As Param
    Public Wk As Param
    Public Wv As Param
    Public Wo As Param
    Public Bq As Param
    Public Bk As Param
    Public Bv As Param
    Public Bo As Param
    Public Gamma1 As Param
    Public Beta1 As Param
    Public Gamma2 As Param
    Public Beta2 As Param
    Public W1 As Param
    Public B1 As Param
    Public W2 As Param
    Public B2 As Param
    Public GammaF As Param
    Public BetaF As Param

    Public AllParams As New List(Of Param)()

    ' 注意: VB.NET は識別子の大文字・小文字を区別しないため、
    ' 引数名をフィールド名と同じ (先頭だけ小文字など) にすると、
    ' 引数がフィールドを隠してしまい、代入が「引数への自己代入」になる。
    ' 以前は VocabSize = vocabSize / DimSize = dimSize / Context = context と
    ' 書いていたためフィールドが 0 のままになり、Wq などが 0x0 の Tensor になって
    ' 学習時の SliceCols() で IndexOutOfRangeException が出ていた。
    ' (Context だけはフィールド初期値 =16 のおかげで偶然動いていた)
    ' 対策: 引数名を変えて、代入は Me. でフィールドだと明示する。
    Public Sub New(vocabCount As Integer, dimCount As Integer, contextLen As Integer)
        Me.VocabSize = vocabCount
        Me.DimSize = dimCount
        Me.Context = contextLen
        Me.HeadDim = dimCount \ Me.NumHeads
        Me.HiddenDim = dimCount * 4
        InitParams()
    End Sub

    Private Function MakeParam(data As Tensor) As Param
        Dim p As New Param(data)
        AllParams.Add(p)
        Return p
    End Function

    Private Function OnesVec(d As Integer) As Tensor
        Return New Tensor(1, d, 1.0)
    End Function

    Private Function ZerosVec(d As Integer) As Tensor
        Return New Tensor(1, d, 0.0)
    End Function

    Private Sub InitParams()
        AllParams.Clear()
        Dim d = DimSize
        Dim s = 1.0 / Math.Sqrt(d)
        Emb = MakeParam(Tensor.Randn(VocabSize, d, Rng, 0.1))
        Pos = MakeParam(Tensor.Randn(Context, d, Rng, 0.02))
        Wq = MakeParam(Tensor.Randn(d, d, Rng, s))
        Wk = MakeParam(Tensor.Randn(d, d, Rng, s))
        Wv = MakeParam(Tensor.Randn(d, d, Rng, s))
        Wo = MakeParam(Tensor.Randn(d, d, Rng, s))
        Bq = MakeParam(ZerosVec(d))
        Bk = MakeParam(ZerosVec(d))
        Bv = MakeParam(ZerosVec(d))
        Bo = MakeParam(ZerosVec(d))
        Gamma1 = MakeParam(OnesVec(d))
        Beta1 = MakeParam(ZerosVec(d))
        Gamma2 = MakeParam(OnesVec(d))
        Beta2 = MakeParam(ZerosVec(d))
        W1 = MakeParam(Tensor.Randn(d, HiddenDim, Rng, s))
        B1 = MakeParam(ZerosVec(HiddenDim))
        W2 = MakeParam(Tensor.Randn(HiddenDim, d, Rng, 1.0 / Math.Sqrt(HiddenDim)))
        B2 = MakeParam(ZerosVec(d))
        GammaF = MakeParam(OnesVec(d))
        BetaF = MakeParam(ZerosVec(d))
    End Sub

    Public Sub ZeroGrads()
        For Each p In AllParams
            p.ZeroGrad()
        Next
    End Sub

    ''' <summary>保存・読み込み用: 名前付きで全パラメータを決まった順番で返す。</summary>
    Public Function NamedParams() As List(Of Tuple(Of String, Param))
        Dim list As New List(Of Tuple(Of String, Param))()
        list.Add(Tuple.Create("Emb", Emb))
        list.Add(Tuple.Create("Pos", Pos))
        list.Add(Tuple.Create("Wq", Wq))
        list.Add(Tuple.Create("Wk", Wk))
        list.Add(Tuple.Create("Wv", Wv))
        list.Add(Tuple.Create("Wo", Wo))
        list.Add(Tuple.Create("Bq", Bq))
        list.Add(Tuple.Create("Bk", Bk))
        list.Add(Tuple.Create("Bv", Bv))
        list.Add(Tuple.Create("Bo", Bo))
        list.Add(Tuple.Create("Gamma1", Gamma1))
        list.Add(Tuple.Create("Beta1", Beta1))
        list.Add(Tuple.Create("Gamma2", Gamma2))
        list.Add(Tuple.Create("Beta2", Beta2))
        list.Add(Tuple.Create("W1", W1))
        list.Add(Tuple.Create("B1", B1))
        list.Add(Tuple.Create("W2", W2))
        list.Add(Tuple.Create("B2", B2))
        list.Add(Tuple.Create("GammaF", GammaF))
        list.Add(Tuple.Create("BetaF", BetaF))
        Return list
    End Function

    '--- forward ---

    Public Function Forward(ids As Integer(), targets As Integer()) As ForwardCache
        Dim cache As New ForwardCache()
        Dim t = ids.Length
        cache.Ids = ids
        cache.T = t
        If targets Is Nothing Then
            cache.Targets = ids
        Else
            cache.Targets = targets
        End If
        Dim d = DimSize

        ' 埋め込み + 位置埋め込み
        Dim x0 As New Tensor(t, d)
        For i = 0 To t - 1
            Dim erow = Emb.Data.GetRow(ids(i))
            Dim prow = Pos.Data.GetRow(i)
            For j = 0 To d - 1
                x0.Data(i * d + j) = erow(j) + prow(j)
            Next
        Next
        cache.X0 = x0

        Dim ln1 As LNCache = Nothing
        cache.A = LayerNormOps.Forward(x0, Gamma1.Data, Beta1.Data, ln1)
        cache.Ln1Cache = ln1

        cache.Q = TensorOps.AddBias(TensorOps.MatMul(cache.A, Wq.Data), Bq.Data)
        cache.K = TensorOps.AddBias(TensorOps.MatMul(cache.A, Wk.Data), Bk.Data)
        cache.V = TensorOps.AddBias(TensorOps.MatMul(cache.A, Wv.Data), Bv.Data)

        ' ヘッドごとに注意を計算する
        Dim concat As New Tensor(t, d)
        Dim scale = 1.0 / Math.Sqrt(HeadDim)
        For h = 0 To NumHeads - 1
            Dim qh = SliceCols(cache.Q, h * HeadDim, HeadDim)
            Dim kh = SliceCols(cache.K, h * HeadDim, HeadDim)
            Dim vh = SliceCols(cache.V, h * HeadDim, HeadDim)
            cache.QHeads.Add(qh)
            cache.KHeads.Add(kh)
            cache.VHeads.Add(vh)
            Dim scores = TensorOps.Scale(TensorOps.MatMul(qh, TensorOps.Transpose(kh)), scale)
            Dim attn = TensorOps.SoftmaxRows(scores, True)
            cache.AttnHeads.Add(attn)
            Dim outH = TensorOps.MatMul(attn, vh)
            For i = 0 To t - 1
                For j = 0 To HeadDim - 1
                    concat.Data(i * d + h * HeadDim + j) = outH.Data(i * HeadDim + j)
                Next
            Next
        Next
        cache.AttnConcat = concat
        cache.AttnOut = TensorOps.AddBias(TensorOps.MatMul(concat, Wo.Data), Bo.Data)
        cache.X1 = TensorOps.Add(x0, cache.AttnOut)

        Dim ln2 As LNCache = Nothing
        cache.B = LayerNormOps.Forward(cache.X1, Gamma2.Data, Beta2.Data, ln2)
        cache.Ln2Cache = ln2
        cache.HiddenPre = TensorOps.AddBias(TensorOps.MatMul(cache.B, W1.Data), B1.Data)
        cache.Hidden = TensorOps.TanhTensor(cache.HiddenPre)
        cache.MlpOut = TensorOps.AddBias(TensorOps.MatMul(cache.Hidden, W2.Data), B2.Data)
        cache.X2 = TensorOps.Add(cache.X1, cache.MlpOut)

        Dim lnf As LNCache = Nothing
        cache.H = LayerNormOps.Forward(cache.X2, GammaF.Data, BetaF.Data, lnf)
        cache.LnFCache = lnf

        cache.Logits = TensorOps.MatMul(cache.H, TensorOps.Transpose(Emb.Data))
        cache.Probs = TensorOps.SoftmaxRows(cache.Logits, False)
        Return cache
    End Function

    ''' <summary>平均クロスエントロピー損失。targets[i] は ids[i] の「次のトークン」。</summary>
    Public Function Loss(cache As ForwardCache) As Double
        Dim t = cache.T
        Dim sum = 0.0
        For i = 0 To t - 1
            Dim tgt = cache.Targets(i)
            Dim p = cache.Probs.Data(i * VocabSize + tgt)
            If p < 0.0000000001 Then p = 0.0000000001
            sum += -Math.Log(p)
        Next
        Return sum / t
    End Function

    '--- backward (勾配を各 Param.Grad に加算する) ---

    Public Sub Backward(cache As ForwardCache)
        Dim t = cache.T
        Dim d = DimSize
        Dim v = VocabSize

        ' dLogits: probs のコピーから、正解のところだけ 1 を引いて T で割る
        Dim dLogits = cache.Probs.Clone()
        For i = 0 To t - 1
            dLogits.Data(i * v + cache.Targets(i)) -= 1.0
        Next
        For i = 0 To dLogits.Data.Length - 1
            dLogits.Data(i) /= t
        Next

        ' LMヘッド (重み共有): dH = dLogits @ Emb, dEmb += dLogits^T @ H
        Dim dH = TensorOps.MatMul(dLogits, Emb.Data)
        TensorOps.AddInto(Emb.Grad, TensorOps.MatMul(TensorOps.Transpose(dLogits), cache.H))

        ' 最終 LayerNorm
        Dim dX2 As Tensor = Nothing
        Dim dGammaF As Tensor = Nothing
        Dim dBetaF As Tensor = Nothing
        LayerNormOps.Backward(dH, cache.LnFCache, GammaF.Data, dX2, dGammaF, dBetaF)
        TensorOps.AddInto(GammaF.Grad, dGammaF)
        TensorOps.AddInto(BetaF.Grad, dBetaF)

        ' 残差 x2 = x1 + mlpOut
        Dim dm = dX2.Clone()
        Dim dx1 = dX2.Clone()

        ' MLP: mlpOut = hidden @ W2 + b2
        Dim dHidden = TensorOps.MatMul(dm, TensorOps.Transpose(W2.Data))
        TensorOps.AddInto(W2.Grad, TensorOps.MatMul(TensorOps.Transpose(cache.Hidden), dm))
        TensorOps.AddInto(B2.Grad, SumRows(dm))
        ' tanh の微分: 1 - hidden^2
        Dim dHiddenPre As New Tensor(t, HiddenDim)
        For i = 0 To dHidden.Data.Length - 1
            Dim hv = cache.Hidden.Data(i)
            dHiddenPre.Data(i) = dHidden.Data(i) * (1.0 - hv * hv)
        Next
        Dim dB = TensorOps.MatMul(dHiddenPre, TensorOps.Transpose(W1.Data))
        TensorOps.AddInto(W1.Grad, TensorOps.MatMul(TensorOps.Transpose(cache.B), dHiddenPre))
        TensorOps.AddInto(B1.Grad, SumRows(dHiddenPre))

        ' LN2
        Dim dx1Mlp As Tensor = Nothing
        Dim dGamma2 As Tensor = Nothing
        Dim dBeta2 As Tensor = Nothing
        LayerNormOps.Backward(dB, cache.Ln2Cache, Gamma2.Data, dx1Mlp, dGamma2, dBeta2)
        TensorOps.AddInto(Gamma2.Grad, dGamma2)
        TensorOps.AddInto(Beta2.Grad, dBeta2)
        TensorOps.AddInto(dx1, dx1Mlp)

        ' 注意の出力射影: attnOut = concat @ Wo + bo
        Dim dConcat = TensorOps.MatMul(dx1, TensorOps.Transpose(Wo.Data))
        TensorOps.AddInto(Wo.Grad, TensorOps.MatMul(TensorOps.Transpose(cache.AttnConcat), dx1))
        TensorOps.AddInto(Bo.Grad, SumRows(dx1))
        ' 残差 x1 = x0 + attnOut
        Dim dx0 = dx1.Clone()

        ' ヘッドごとの逆伝播
        Dim dQ As New Tensor(t, d)
        Dim dK As New Tensor(t, d)
        Dim dV As New Tensor(t, d)
        Dim scale = 1.0 / Math.Sqrt(HeadDim)
        For h = 0 To NumHeads - 1
            Dim dOutH = SliceCols(dConcat, h * HeadDim, HeadDim)
            Dim ah = cache.AttnHeads(h)
            Dim vh = cache.VHeads(h)
            Dim qh = cache.QHeads(h)
            Dim kh = cache.KHeads(h)
            Dim dAh = TensorOps.MatMul(dOutH, TensorOps.Transpose(vh))
            Dim dVh = TensorOps.MatMul(TensorOps.Transpose(ah), dOutH)
            Dim dSh = SoftmaxBackward(ah, dAh, True)
            Dim dQh = TensorOps.Scale(TensorOps.MatMul(dSh, kh), scale)
            Dim dKh = TensorOps.Scale(TensorOps.MatMul(TensorOps.Transpose(dSh), qh), scale)
            SetSliceCols(dQ, dQh, h * HeadDim)
            SetSliceCols(dK, dKh, h * HeadDim)
            SetSliceCols(dV, dVh, h * HeadDim)
        Next

        Dim dAq = TensorOps.MatMul(dQ, TensorOps.Transpose(Wq.Data))
        Dim dAk = TensorOps.MatMul(dK, TensorOps.Transpose(Wk.Data))
        Dim dAv = TensorOps.MatMul(dV, TensorOps.Transpose(Wv.Data))
        TensorOps.AddInto(Wq.Grad, TensorOps.MatMul(TensorOps.Transpose(cache.A), dQ))
        TensorOps.AddInto(Wk.Grad, TensorOps.MatMul(TensorOps.Transpose(cache.A), dK))
        TensorOps.AddInto(Wv.Grad, TensorOps.MatMul(TensorOps.Transpose(cache.A), dV))
        TensorOps.AddInto(Bq.Grad, SumRows(dQ))
        TensorOps.AddInto(Bk.Grad, SumRows(dK))
        TensorOps.AddInto(Bv.Grad, SumRows(dV))

        Dim da = TensorOps.Add(TensorOps.Add(dAq, dAk), dAv)

        ' LN1
        Dim dx0Ln As Tensor = Nothing
        Dim dGamma1 As Tensor = Nothing
        Dim dBeta1 As Tensor = Nothing
        LayerNormOps.Backward(da, cache.Ln1Cache, Gamma1.Data, dx0Ln, dGamma1, dBeta1)
        TensorOps.AddInto(Gamma1.Grad, dGamma1)
        TensorOps.AddInto(Beta1.Grad, dBeta1)
        TensorOps.AddInto(dx0, dx0Ln)

        ' 埋め込みと位置埋め込みへ。同じトークンが複数回出れば勾配は足し合わされる。
        For i = 0 To t - 1
            Dim id = cache.Ids(i)
            For j = 0 To d - 1
                Emb.Grad.Data(id * d + j) += dx0.Data(i * d + j)
                Pos.Grad.Data(i * d + j) += dx0.Data(i * d + j)
            Next
        Next
    End Sub

    Private Shared Function SoftmaxBackward(probs As Tensor, dOut As Tensor, maskFuture As Boolean) As Tensor
        Dim t = probs.Rows
        Dim n = probs.Cols
        Dim dS As New Tensor(t, n)
        For i = 0 To t - 1
            Dim dot = 0.0
            For j = 0 To n - 1
                If maskFuture AndAlso j > i Then Continue For
                dot += dOut.Data(i * n + j) * probs.Data(i * n + j)
            Next
            For j = 0 To n - 1
                If maskFuture AndAlso j > i Then
                    dS.Data(i * n + j) = 0.0
                Else
                    dS.Data(i * n + j) = probs.Data(i * n + j) * (dOut.Data(i * n + j) - dot)
                End If
            Next
        Next
        Return dS
    End Function

    Private Shared Function SliceCols(a As Tensor, colStart As Integer, colCount As Integer) As Tensor
        Dim t As New Tensor(a.Rows, colCount)
        For i = 0 To a.Rows - 1
            For j = 0 To colCount - 1
                t.Data(i * colCount + j) = a.Data(i * a.Cols + colStart + j)
            Next
        Next
        Return t
    End Function

    Private Shared Sub SetSliceCols(dst As Tensor, src As Tensor, colStart As Integer)
        For i = 0 To src.Rows - 1
            For j = 0 To src.Cols - 1
                dst.Data(i * dst.Cols + colStart + j) = src.Data(i * src.Cols + j)
            Next
        Next
    End Sub

    Private Shared Function SumRows(a As Tensor) As Tensor
        Dim s As New Tensor(1, a.Cols)
        For i = 0 To a.Rows - 1
            For j = 0 To a.Cols - 1
                s.Data(j) += a.Data(i * a.Cols + j)
            Next
        Next
        Return s
    End Function

    '--- 最適化 (Adam) ---

    Public Sub AdamUpdate(lr As Double)
        AdamStep += 1
        Dim b1 = 0.9
        Dim b2 = 0.999
        Dim eps = 0.00000001
        Dim bc1 = 1.0 - Math.Pow(b1, AdamStep)
        Dim bc2 = 1.0 - Math.Pow(b2, AdamStep)
        For Each p In AllParams
            For i = 0 To p.Data.Data.Length - 1
                Dim g = p.Grad.Data(i)
                p.M.Data(i) = b1 * p.M.Data(i) + (1.0 - b1) * g
                p.V.Data(i) = b2 * p.V.Data(i) + (1.0 - b2) * g * g
                Dim mHat = p.M.Data(i) / bc1
                Dim vHat = p.V.Data(i) / bc2
                p.Data.Data(i) -= lr * mHat / (Math.Sqrt(vHat) + eps)
            Next
        Next
    End Sub

    ''' <summary>
    ''' windows: 長さ Context+1 のID列のリスト。
    ''' input = 先頭 Context 個、target = 末尾 Context 個 (1つずれたもの)。
    ''' 8個分まとめて勾配をためてから Adam で1回更新する。
    ''' </summary>
    Public Function TrainBatch(windows As List(Of Integer()), lr As Double) As Double
        ZeroGrads()
        Dim total = 0.0
        For Each w In windows
            Dim input(Context - 1) As Integer
            Dim target(Context - 1) As Integer
            Array.Copy(w, 0, input, 0, Context)
            Array.Copy(w, 1, target, 0, Context)
            Dim cache = Forward(input, target)
            total += Loss(cache)
            Backward(cache)
        Next
        AdamUpdate(lr)
        Dim avg = total / windows.Count
        ' 画面の描画 (UIスレッド) が同時に LossHistory を読むので、追加はロックする。
        SyncLock LossHistory
            LossHistory.Add(avg)
        End SyncLock
        Return avg
    End Function

    '--- 生成 ---

    ''' <summary>
    ''' プロンプトの続きを1トークンずつ生成する。各ステップの上位5候補を残す。
    ''' temperature が高いほどランダムに、小さいほど確信の高いものを選ぶ。
    ''' </summary>
    Public Function Generate(promptIds As List(Of Integer), maxNew As Integer,
                             temperature As Double, greedy As Boolean,
                             ByRef steps As List(Of GenerationStep)) As List(Of Integer)
        steps = New List(Of GenerationStep)()
        Dim ids As New List(Of Integer)(promptIds)
        For s = 0 To maxNew - 1
            Dim start = Math.Max(0, ids.Count - Context)
            Dim inputLen = ids.Count - start
            Dim input(inputLen - 1) As Integer
            For i = 0 To inputLen - 1
                input(i) = ids(start + i)
            Next
            Dim cache = Forward(input, Nothing)
            Dim last = inputLen - 1
            ' 最終位置のロジットに温度をかけて softmax
            Dim logits(cache.Logits.Cols - 1) As Double
            For j = 0 To logits.Length - 1
                logits(j) = cache.Logits.Data(last * cache.Logits.Cols + j) / Math.Max(0.05, temperature)
            Next
            Dim mx = logits.Max()
            Dim probs(logits.Length - 1) As Double
            Dim sum = 0.0
            For j = 0 To logits.Length - 1
                probs(j) = Math.Exp(logits(j) - mx)
                sum += probs(j)
            Next
            For j = 0 To probs.Length - 1
                probs(j) /= sum
            Next
            Dim order = Enumerable.Range(0, probs.Length).OrderByDescending(Function(j) probs(j)).Take(5).ToList()
            Dim stepItem As New GenerationStep()
            stepItem.ContextIds = New List(Of Integer)(input)
            For Each j In order
                Dim tp As New TopPrediction()
                tp.Id = j
                tp.Prob = probs(j)
                stepItem.Top5.Add(tp)
            Next
            Dim chosen As Integer
            If greedy Then
                chosen = order(0)
            Else
                Dim r = Rng.NextDouble()
                Dim acc = 0.0
                chosen = order(0)
                For j = 0 To probs.Length - 1
                    acc += probs(j)
                    If r <= acc Then
                        chosen = j
                        Exit For
                    End If
                Next
            End If
            stepItem.ChosenId = chosen
            steps.Add(stepItem)
            ids.Add(chosen)
            If chosen = BpeTokenizer.EOS_ID Then Exit For
        Next
        Return ids
    End Function

    '--- 見るための道具 ---

    Public Function EmbeddingRow(id As Integer) As Double()
        Return Emb.Data.GetRow(id)
    End Function

    ''' <summary>
    ''' あるトークンに一番向きが近いトークンたち (コサイン類似度順)。
    ''' ただし生のベクトルのまま比べると、全トークンに共通の大きな成分
    ''' (平均ベクトル) のせいで何とでも cos 0.8〜0.9 になってしまい、
    ''' 「みかん-りんご」と「みかん-山」の差が見えなくなる。
    ''' そこで語彙全体の平均を引いてから (中心化してから) 比べる。
    ''' PCA の地図も同じく中心化しているので、見え方が一致する。
    ''' </summary>
    Public Function TopSimilar(id As Integer, k As Integer) As List(Of SimilarToken)
        Dim d = DimSize
        ' 語彙全体の平均ベクトル
        Dim mean(d - 1) As Double
        For v = 0 To VocabSize - 1
            Dim row = EmbeddingRow(v)
            For j = 0 To d - 1
                mean(j) += row(j)
            Next
        Next
        For j = 0 To d - 1
            mean(j) /= VocabSize
        Next
        Dim centered = Function(row As Double()) As Double()
            Dim c(d - 1) As Double
            For j = 0 To d - 1
                c(j) = row(j) - mean(j)
            Next
            Return c
        End Function
        Dim base = centered(EmbeddingRow(id))
        Dim list As New List(Of SimilarToken)()
        For v = 0 To VocabSize - 1
            If v = id Then Continue For
            Dim st As New SimilarToken()
            st.Id = v
            st.Score = TensorOps.Cosine(base, centered(EmbeddingRow(v)))
            list.Add(st)
        Next
        list.Sort(Function(a, b) b.Score.CompareTo(a.Score))
        If list.Count > k Then list = list.Take(k).ToList()
        Return list
    End Function

    ''' <summary>
    ''' 埋め込みを2次元に落とす (PCA: 共分散の大きい固有ベクトル2本)。
    ''' 固有ベクトルは「みかん・りんごが集まる向き」のような、
    ''' データの中で一番ばらつきの大きい向きを表す。
    ''' </summary>
    Public Function PcaProject() As List(Of PcaPoint)
        Dim d = DimSize
        Dim v = VocabSize
        Dim mean(d - 1) As Double
        For i = 0 To v - 1
            For j = 0 To d - 1
                mean(j) += Emb.Data.Data(i * d + j)
            Next
        Next
        For j = 0 To d - 1
            mean(j) /= v
        Next
        ' 共分散 C = X^T X / V (d x d)
        Dim cov As New Tensor(d, d)
        For i = 0 To v - 1
            For a = 0 To d - 1
                Dim xa = Emb.Data.Data(i * d + a) - mean(a)
                For b = 0 To d - 1
                    cov.Data(a * d + b) += xa * (Emb.Data.Data(i * d + b) - mean(b))
                Next
            Next
        Next
        For i = 0 To cov.Data.Length - 1
            cov.Data(i) /= v
        Next
        Dim v1 = PowerIteration(cov, 200)
        ' 第1成分を引いてから、もう一度
        Dim lambda1 = Rayleigh(cov, v1)
        Dim cov2 = cov.Clone()
        For a = 0 To d - 1
            For b = 0 To d - 1
                cov2.Data(a * d + b) -= lambda1 * v1(a) * v1(b)
            Next
        Next
        Dim v2 = PowerIteration(cov2, 200)
        Dim pts As New List(Of PcaPoint)()
        For i = 0 To v - 1
            Dim row = EmbeddingRow(i)
            Dim x = 0.0
            Dim y = 0.0
            For j = 0 To d - 1
                x += (row(j) - mean(j)) * v1(j)
                y += (row(j) - mean(j)) * v2(j)
            Next
            Dim pt As New PcaPoint()
            pt.Id = i
            pt.X = x
            pt.Y = y
            pts.Add(pt)
        Next
        Return pts
    End Function

    Private Function PowerIteration(cov As Tensor, iters As Integer) As Double()
        Dim d = cov.Rows
        Dim vec(d - 1) As Double
        For i = 0 To d - 1
            vec(i) = Rng.NextDouble() - 0.5
        Next
        NormalizeVec(vec)
        For it = 0 To iters - 1
            Dim nxt(d - 1) As Double
            For a = 0 To d - 1
                Dim s = 0.0
                For b = 0 To d - 1
                    s += cov.Data(a * d + b) * vec(b)
                Next
                nxt(a) = s
            Next
            NormalizeVec(nxt)
            vec = nxt
        Next
        Return vec
    End Function

    Private Shared Function Rayleigh(cov As Tensor, vec As Double()) As Double
        Dim d = cov.Rows
        Dim num = 0.0
        Dim den = 0.0
        For a = 0 To d - 1
            Dim s = 0.0
            For b = 0 To d - 1
                s += cov.Data(a * d + b) * vec(b)
            Next
            num += vec(a) * s
            den += vec(a) * vec(a)
        Next
        If den = 0 Then Return 0.0
        Return num / den
    End Function

    Private Shared Sub NormalizeVec(ByRef vec As Double())
        Dim n = 0.0
        For i = 0 To vec.Length - 1
            n += vec(i) * vec(i)
        Next
        n = Math.Sqrt(n)
        If n = 0 Then Return
        For i = 0 To vec.Length - 1
            vec(i) /= n
        Next
    End Sub
End Class
