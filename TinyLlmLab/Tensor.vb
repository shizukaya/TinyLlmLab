Imports System

''' <summary>
''' 極小モデル用の、最低限の多次元配列ライブラリ。
''' NumPy は使わない。2次元 (行 x 列) の行優先 (row-major) 配列が基本。
''' 1次元ベクトルは 1行 x N または N行 x 1 の Tensor として扱う。
''' 32 / 64 次元なら普通の Double 配列で十分速い。
''' 4096 / 65536 次元にすると、ここがボトルネックになるのが目で見て分かる
''' (そのときは行列積だけ GPU / 並列化に置き換える、という学びも含む)。
''' </summary>
Public Class Tensor
    Public Rows As Integer
    Public Cols As Integer
    ''' <summary>行優先: Data(r * Cols + c)</summary>
    Public Data As Double()

    Public Sub New(r As Integer, c As Integer)
        Rows = r
        Cols = c
        ReDim Data(r * c - 1)
    End Sub

    Public Sub New(r As Integer, c As Integer, fill As Double)
        Rows = r
        Cols = c
        ReDim Data(r * c - 1)
        For i = 0 To Data.Length - 1
            Data(i) = fill
        Next
    End Sub

    Public Function GetValue(r As Integer, c As Integer) As Double
        Return Data(r * Cols + c)
    End Function

    Public Sub SetValue(r As Integer, c As Integer, v As Double)
        Data(r * Cols + c) = v
    End Sub

    Public Function Clone() As Tensor
        Dim t As New Tensor(Rows, Cols)
        Array.Copy(Data, t.Data, Data.Length)
        Return t
    End Function

    Public Sub FillZero()
        Array.Clear(Data, 0, Data.Length)
    End Sub

    ''' <summary>1行分を Double() で取り出す (表示・コサイン類似度用)。</summary>
    Public Function GetRow(r As Integer) As Double()
        Dim v(Cols - 1) As Double
        Array.Copy(Data, r * Cols, v, 0, Cols)
        Return v
    End Function

    Public Sub SetRow(r As Integer, v As Double())
        Array.Copy(v, 0, Data, r * Cols, Cols)
    End Sub

    Public Shared Function Zeros(r As Integer, c As Integer) As Tensor
        Return New Tensor(r, c)
    End Function

    ''' <summary>平均0、標準偏差 scale の正規乱数で初期化 (Box-Muller法)。</summary>
    Public Shared Function Randn(r As Integer, c As Integer, rng As Random, scale As Double) As Tensor
        Dim t As New Tensor(r, c)
        Dim i = 0
        While i < t.Data.Length
            Dim u1 = 1.0 - rng.NextDouble()
            Dim u2 = rng.NextDouble()
            Dim mag = scale * Math.Sqrt(-2.0 * Math.Log(u1))
            t.Data(i) = mag * Math.Cos(2.0 * Math.PI * u2)
            i += 1
            If i < t.Data.Length Then
                t.Data(i) = mag * Math.Sin(2.0 * Math.PI * u2)
                i += 1
            End If
        End While
        Return t
    End Function
End Class

''' <summary>学習で使うパラメータ1個分: 値・勾配・Adamの m / v をまとめて持つ。</summary>
Public Class Param
    Public Data As Tensor
    Public Grad As Tensor
    Public M As Tensor
    Public V As Tensor

    Public Sub New(data As Tensor)
        Me.Data = data
        Grad = Tensor.Zeros(data.Rows, data.Cols)
        M = Tensor.Zeros(data.Rows, data.Cols)
        V = Tensor.Zeros(data.Rows, data.Cols)
    End Sub

    Public Sub ZeroGrad()
        Grad.FillZero()
    End Sub
End Class

Public Module TensorOps
    Public Function MatMul(a As Tensor, b As Tensor) As Tensor
        ' a: (m,k) x b: (k,n) -> (m,n)
        Dim m = a.Rows
        Dim k = a.Cols
        Dim n = b.Cols
        Dim c As New Tensor(m, n)
        For i = 0 To m - 1
            For j = 0 To n - 1
                Dim s = 0.0
                For p = 0 To k - 1
                    s += a.Data(i * k + p) * b.Data(p * n + j)
                Next
                c.Data(i * n + j) = s
            Next
        Next
        Return c
    End Function

    ''' <summary>dC/dA = dC @ B^T, dC/dB = A^T @ dC 用に転置も用意する。</summary>
    Public Function Transpose(a As Tensor) As Tensor
        Dim t As New Tensor(a.Cols, a.Rows)
        For i = 0 To a.Rows - 1
            For j = 0 To a.Cols - 1
                t.Data(j * a.Rows + i) = a.Data(i * a.Cols + j)
            Next
        Next
        Return t
    End Function

    Public Function Add(a As Tensor, b As Tensor) As Tensor
        Dim c As New Tensor(a.Rows, a.Cols)
        For i = 0 To a.Data.Length - 1
            c.Data(i) = a.Data(i) + b.Data(i)
        Next
        Return c
    End Function

    Public Sub AddInto(dst As Tensor, src As Tensor)
        For i = 0 To dst.Data.Length - 1
            dst.Data(i) += src.Data(i)
        Next
    End Sub

    ''' <summary>各行に同じベクトル bias (長さ=Cols) を足す。Q/K/V や MLP のバイアス用。</summary>
    Public Function AddBias(a As Tensor, bias As Tensor) As Tensor
        Dim c As New Tensor(a.Rows, a.Cols)
        For i = 0 To a.Rows - 1
            For j = 0 To a.Cols - 1
                c.Data(i * a.Cols + j) = a.Data(i * a.Cols + j) + bias.Data(j)
            Next
        Next
        Return c
    End Function

    Public Function Scale(a As Tensor, s As Double) As Tensor
        Dim c As New Tensor(a.Rows, a.Cols)
        For i = 0 To a.Data.Length - 1
            c.Data(i) = a.Data(i) * s
        Next
        Return c
    End Function

    Public Function TanhTensor(a As Tensor) As Tensor
        Dim c As New Tensor(a.Rows, a.Cols)
        For i = 0 To a.Data.Length - 1
            c.Data(i) = Math.Tanh(a.Data(i))
        Next
        Return c
    End Function

    ''' <summary>
    ''' 行ごとに softmax。maskFuture=True なら j &gt; i を -inf にする
    ''' (未来のトークンを見ない = 因果マスク。これが「次を予測する」学習の要)。
    ''' </summary>
    Public Function SoftmaxRows(a As Tensor, maskFuture As Boolean) As Tensor
        Dim c As New Tensor(a.Rows, a.Cols)
        For i = 0 To a.Rows - 1
            Dim mx = Double.NegativeInfinity
            For j = 0 To a.Cols - 1
                If maskFuture AndAlso j > i Then Continue For
                Dim v = a.Data(i * a.Cols + j)
                If v > mx Then mx = v
            Next
            Dim sum = 0.0
            For j = 0 To a.Cols - 1
                If maskFuture AndAlso j > i Then
                    c.Data(i * a.Cols + j) = 0.0
                Else
                    Dim e = Math.Exp(a.Data(i * a.Cols + j) - mx)
                    c.Data(i * a.Cols + j) = e
                    sum += e
                End If
            Next
            If sum > 0 Then
                For j = 0 To a.Cols - 1
                    c.Data(i * a.Cols + j) /= sum
                Next
            End If
        Next
        Return c
    End Function

    '--- ベクトル (Double()) 用の小物。コサイン類似度や PCA で使う ---

    Public Function Dot(a As Double(), b As Double()) As Double
        Dim s = 0.0
        For i = 0 To a.Length - 1
            s += a(i) * b(i)
        Next
        Return s
    End Function

    Public Function Norm(a As Double()) As Double
        Return Math.Sqrt(Dot(a, a))
    End Function

    ''' <summary>2つのベクトルの向きの近さ。1に近いほど同じ向き。</summary>
    Public Function Cosine(a As Double(), b As Double()) As Double
        Dim na = Norm(a)
        Dim nb = Norm(b)
        If na = 0 OrElse nb = 0 Then Return 0.0
        Return Dot(a, b) / (na * nb)
    End Function
End Module

''' <summary>LayerNorm の forward で覚えておくもの。backward で使う。</summary>
Public Class LNCache
    Public Mean As Double()
    Public InvStd As Double()
    Public Xhat As Tensor
End Class

Public Module LayerNormOps
    Public Const LN_EPS As Double = 0.00001

    Public Function Forward(x As Tensor, gamma As Tensor, beta As Tensor, ByRef cache As LNCache) As Tensor
        Dim t = x.Rows
        Dim d = x.Cols
        cache = New LNCache()
        ReDim cache.Mean(t - 1)
        ReDim cache.InvStd(t - 1)
        cache.Xhat = New Tensor(t, d)
        Dim y As New Tensor(t, d)
        For i = 0 To t - 1
            Dim mu = 0.0
            For j = 0 To d - 1
                mu += x.Data(i * d + j)
            Next
            mu /= d
            Dim var = 0.0
            For j = 0 To d - 1
                Dim diff = x.Data(i * d + j) - mu
                var += diff * diff
            Next
            var /= d
            Dim inv = 1.0 / Math.Sqrt(var + LN_EPS)
            cache.Mean(i) = mu
            cache.InvStd(i) = inv
            For j = 0 To d - 1
                Dim xh = (x.Data(i * d + j) - mu) * inv
                cache.Xhat.Data(i * d + j) = xh
                y.Data(i * d + j) = gamma.Data(j) * xh + beta.Data(j)
            Next
        Next
        Return y
    End Function

    ''' <summary>
    ''' dy: y への勾配。dx / dGamma / dBeta を返す。
    ''' 式: dx = inv * (dxhat - mean(dxhat) - xhat*mean(dxhat*xhat))
    ''' </summary>
    Public Sub Backward(dy As Tensor, cache As LNCache, gamma As Tensor,
                        ByRef dx As Tensor, ByRef dGamma As Tensor, ByRef dBeta As Tensor)
        Dim t = dy.Rows
        Dim d = dy.Cols
        dx = New Tensor(t, d)
        dGamma = New Tensor(1, d)
        dBeta = New Tensor(1, d)
        For i = 0 To t - 1
            Dim inv = cache.InvStd(i)
            Dim dxhat(d - 1) As Double
            For j = 0 To d - 1
                dxhat(j) = dy.Data(i * d + j) * gamma.Data(j)
                dGamma.Data(j) += dy.Data(i * d + j) * cache.Xhat.Data(i * d + j)
                dBeta.Data(j) += dy.Data(i * d + j)
            Next
            Dim meanDx = 0.0
            Dim meanDxXh = 0.0
            For j = 0 To d - 1
                meanDx += dxhat(j)
                meanDxXh += dxhat(j) * cache.Xhat.Data(i * d + j)
            Next
            meanDx /= d
            meanDxXh /= d
            For j = 0 To d - 1
                dx.Data(i * d + j) = inv * (dxhat(j) - meanDx - cache.Xhat.Data(i * d + j) * meanDxXh)
            Next
        Next
    End Sub
End Module
