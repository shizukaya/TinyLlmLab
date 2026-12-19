Imports System
Imports System.Collections.Generic
Imports System.IO

''' <summary>保存したモデル1個分。ファイルから読み込んだものをそのまま持つ。</summary>
Public Class ModelBundle
    Public Name As String = ""
    Public CreatedAt As Date = Date.Now
    Public FilePath As String = ""
    Public Tokenizer As BpeTokenizer
    Public Model As TinyTransformer
    Public CorpusText As String = ""
End Class

''' <summary>
''' モデルの保存・読み込み (.tlm ファイル)。
''' モデル (重み) だけでは意味がないので、トークナイザの語彙・マージ表と
''' 学習に使ったコーパス、損失の履歴、Adam のステップ数も一緒に保存する。
''' これで、後から読み込んだモデルでも「みかん」の近所や生成を
''' すぐに比べられる。
'''
''' 形式 (バイナリ、BinaryWriter/Reader で順番に読むだけの素直なもの):
'''   "TLLM1" (文字列), バージョン Int32=1,
'''   名前, 作成日時(ToBinary), d, 文脈長, ヘッド数, 語彙数,
'''   コーパス, MaxMerges, 語彙 (個数 + 文字列),
'''   マージ表 (個数 + 左・右), Adamステップ, 損失履歴 (個数 + Double),
'''   パラメータ (個数 + 名前・行・列・Double列)
''' Windows フォームに依存しないので、コンソールからの検証もできる。
''' </summary>
Public Module ModelStore
    Public Const EXTENSION As String = ".tlm"

    ''' <summary>モデルの保存先フォルダ。exe と同じ場所の models フォルダ。</summary>
    Public Function ModelsFolder() As String
        Dim baseDir = AppDomain.CurrentDomain.BaseDirectory
        If String.IsNullOrEmpty(baseDir) Then baseDir = Directory.GetCurrentDirectory()
        Return Path.Combine(baseDir, "models")
    End Function

    ''' <summary>名前をファイル名に使える形にする。使えない文字は _ にする。</summary>
    Public Function SafeFileName(name As String) As String
        If String.IsNullOrWhiteSpace(name) Then
            Return "model-" & Date.Now.ToString("yyyyMMdd-HHmmss")
        End If
        Dim invalid = Path.GetInvalidFileNameChars()
        Dim chars = name.Trim().ToCharArray()
        For i = 0 To chars.Length - 1
            If Array.IndexOf(invalid, chars(i)) >= 0 Then chars(i) = "_"c
        Next
        Dim safe = New String(chars)
        If safe = "" Then safe = "model-" & Date.Now.ToString("yyyyMMdd-HHmmss")
        Return safe
    End Function

    ' 注意: 引数名を path にすると System.IO.Path が隠れて
    ' Path.GetDirectoryName がコンパイルエラーになる (VB は大文字・小文字を区別しない)。
    ' 前の SliceCols 不具合と同じ罠なので、ここでは filePath を使う。
    Public Sub Save(filePath As String, name As String,
                    tokenizer As BpeTokenizer, model As TinyTransformer,
                    corpusText As String)
        Dim dir = Path.GetDirectoryName(filePath)
        If Not String.IsNullOrEmpty(dir) AndAlso Not Directory.Exists(dir) Then
            Directory.CreateDirectory(dir)
        End If
        Using fs As New FileStream(filePath, FileMode.Create, FileAccess.Write, FileShare.None)
            Using w As New BinaryWriter(fs, System.Text.Encoding.UTF8)
                w.Write("TLLM1")
                w.Write(1)
                w.Write(If(name, ""))
                w.Write(Date.Now.ToBinary())
                w.Write(model.DimSize)
                w.Write(model.Context)
                w.Write(model.NumHeads)
                w.Write(model.VocabSize)
                w.Write(If(corpusText, ""))
                w.Write(tokenizer.MaxMerges)
                w.Write(tokenizer.Vocab.Count)
                For Each s In tokenizer.Vocab
                    w.Write(s)
                Next
                w.Write(tokenizer.Merges.Count)
                For Each m In tokenizer.Merges
                    w.Write(m.Item1)
                    w.Write(m.Item2)
                Next
                w.Write(model.AdamStep)
                w.Write(model.LossHistory.Count)
                For Each v In model.LossHistory
                    w.Write(v)
                Next
                Dim named = model.NamedParams()
                w.Write(named.Count)
                For Each np In named
                    w.Write(np.Item1)
                    w.Write(np.Item2.Data.Rows)
                    w.Write(np.Item2.Data.Cols)
                    For Each v In np.Item2.Data.Data
                        w.Write(v)
                    Next
                Next
            End Using
        End Using
    End Sub

    ''' <summary>ファイルを読み込んで ModelBundle を作る。形式が違うと例外を投げる。</summary>
    Public Function Load(filePath As String) As ModelBundle
        Using fs As New FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read)
            Using r As New BinaryReader(fs, System.Text.Encoding.UTF8)
                Dim magic = r.ReadString()
                If magic <> "TLLM1" Then
                    Throw New InvalidDataException("TinyLLM のモデルファイルではありません: " & filePath)
                End If
                Dim version = r.ReadInt32()
                If version <> 1 Then
                    Throw New InvalidDataException("対応していないバージョンです: " & version)
                End If
                Dim bundle As New ModelBundle()
                bundle.FilePath = filePath
                bundle.Name = r.ReadString()
                bundle.CreatedAt = Date.FromBinary(r.ReadInt64())
                Dim dimSize = r.ReadInt32()
                Dim context = r.ReadInt32()
                Dim numHeads = r.ReadInt32()
                Dim vocabSize = r.ReadInt32()
                bundle.CorpusText = r.ReadString()
                Dim maxMerges = r.ReadInt32()

                ' トークナイザを復元する
                Dim tok As New BpeTokenizer()
                tok.MaxMerges = maxMerges
                Dim vocabCount = r.ReadInt32()
                For i = 0 To vocabCount - 1
                    Dim s = r.ReadString()
                    tok.IdOf(s) = tok.Vocab.Count
                    tok.Vocab.Add(s)
                Next
                Dim mergeCount = r.ReadInt32()
                For i = 0 To mergeCount - 1
                    Dim a = r.ReadString()
                    Dim b = r.ReadString()
                    tok.Merges.Add(Tuple.Create(a, b))
                Next
                bundle.Tokenizer = tok

                Dim adamStep = r.ReadInt32()
                Dim lossCount = r.ReadInt32()
                Dim losses As New List(Of Double)()
                For i = 0 To lossCount - 1
                    losses.Add(r.ReadDouble())
                Next

                ' モデルを作り直して重みを上書きする
                Dim model As New TinyTransformer(vocabSize, dimSize, context)
                If numHeads > 0 AndAlso dimSize Mod numHeads = 0 Then
                    model.NumHeads = numHeads
                    model.HeadDim = dimSize \ numHeads
                End If
                model.AdamStep = adamStep
                model.LossHistory = losses

                Dim byName As New Dictionary(Of String, Param)()
                For Each np In model.NamedParams()
                    byName(np.Item1) = np.Item2
                Next
                Dim paramCount = r.ReadInt32()
                For i = 0 To paramCount - 1
                    Dim pname = r.ReadString()
                    Dim rows = r.ReadInt32()
                    Dim cols = r.ReadInt32()
                    If Not byName.ContainsKey(pname) Then
                        Throw New InvalidDataException("知らないパラメータです: " & pname)
                    End If
                    Dim p = byName(pname)
                    If p.Data.Rows <> rows OrElse p.Data.Cols <> cols Then
                        Throw New InvalidDataException("パラメータの形が合いません: " & pname)
                    End If
                    For k = 0 To rows * cols - 1
                        p.Data.Data(k) = r.ReadDouble()
                    Next
                Next
                bundle.Model = model
                Return bundle
            End Using
        End Using
    End Function

    ''' <summary>フォルダ内の .tlm ファイル一覧 (名前順)。</summary>
    Public Function ListFiles() As List(Of String)
        Dim folder = ModelsFolder()
        Dim list As New List(Of String)()
        If Not Directory.Exists(folder) Then Return list
        For Each f In Directory.GetFiles(folder, "*" & EXTENSION)
            list.Add(f)
        Next
        list.Sort()
        Return list
    End Function
End Module
