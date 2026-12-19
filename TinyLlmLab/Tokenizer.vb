Imports System
Imports System.Collections.Generic
Imports System.Linq
Imports System.Text

''' <summary>
''' サブワード・トークナイザ (BPE-lite)。
''' 本物の BPE と同じ考え方で、やることは3つだけ:
'''   1. 最初は1文字ずつに分ける
'''   2. コーパスで一番よく隣り合うペアをくっつけて新しいトークンにする
'''   3. 2 を指定回数だけ繰り返す (マージ表が残るので、後から見返せる)
''' 日本語は分かち書きがないので、文は「。」と改行で区切ってから1文字ずつにする。
''' 頻出する「は」「です」「果物」などが1トークンに育つのが目で見える。
''' </summary>
Public Class BpeTokenizer
    Public Const PAD_ID As Integer = 0
    Public Const BOS_ID As Integer = 1
    Public Const EOS_ID As Integer = 2
    Public Const UNK_ID As Integer = 3

    Public Vocab As New List(Of String)()          ' id -> 文字列
    Public IdOf As New Dictionary(Of String, Integer)()
    ''' <summary>マージ表: (左, 右) -> 結合後。学習した順番がそのまま適用順。</summary>
    Public Merges As New List(Of Tuple(Of String, String))()
    Public MaxMerges As Integer = 40

    Public ReadOnly Property VocabSize As Integer
        Get
            Return Vocab.Count
        End Get
    End Property

    Public Function TokenText(id As Integer) As String
        If id >= 0 AndAlso id < Vocab.Count Then Return Vocab(id)
        Return "<UNK>"
    End Function

    ''' <summary>コーパスから語彙とマージ表を作る。学習の最初のステップ。</summary>
    Public Sub Build(corpus As String, maxMerges As Integer)
        ' TinyTransformer と同じ罠: 引数 maxMerges がフィールド MaxMerges を隠すので Me. が要る。
        ' ここは初期値 40 と呼び出し側の 40 が偶然一致していたため発症しなかったが、直しておく。
        Me.MaxMerges = maxMerges
        Vocab.Clear()
        IdOf.Clear()
        Merges.Clear()

        ' 特殊トークン4つを先頭に固定する
        Dim specials = {"<PAD>", "<BOS>", "<EOS>", "<UNK>"}
        For Each s In specials
            IdOf(s) = Vocab.Count
            Vocab.Add(s)
        Next

        ' 文に分ける。文をまたいでくっつけないのが大事。
        Dim sentences = SplitSentences(corpus)
        If sentences.Count = 0 Then Return

        ' 初期シンボル = 出てきた文字すべて (頻出順ではなく出現順で集めてからソート)
        Dim chars As New HashSet(Of String)()
        For Each sent In sentences
            For Each sym In ToSymbols(sent)
                chars.Add(sym)
            Next
        Next
        For Each ch In chars.OrderBy(Function(c) c, StringComparer.Ordinal)
            If Not IdOf.ContainsKey(ch) Then
                IdOf(ch) = Vocab.Count
                Vocab.Add(ch)
            End If
        Next

        ' 各文をシンボル列として持つ
        Dim seqs As New List(Of List(Of String))()
        For Each sent In sentences
            seqs.Add(ToSymbols(sent))
        Next

        ' BPEマージ: 一番多いペアをくっつける、を繰り返す
        For m = 0 To maxMerges - 1
            Dim counts As New Dictionary(Of String, Integer)()
            Dim pairKey As New Dictionary(Of String, Tuple(Of String, String))()
            For Each seq In seqs
                For i = 0 To seq.Count - 2
                    Dim a = seq(i)
                    Dim b = seq(i + 1)
                    Dim key = a & vbTab & b
                    If counts.ContainsKey(key) Then
                        counts(key) += 1
                    Else
                        counts(key) = 1
                        pairKey(key) = Tuple.Create(a, b)
                    End If
                Next
            Next
            If counts.Count = 0 Then Exit For
            ' 最頻ペア (同数なら文字列順で決定的に)
            Dim bestKey As String = Nothing
            Dim bestCount = 1 ' 2回以上出るペアだけマージする。1回だけでは覚える意味がない
            For Each kv In counts.OrderBy(Function(kv2) kv2.Key, StringComparer.Ordinal)
                If kv.Value > bestCount Then
                    bestCount = kv.Value
                    bestKey = kv.Key
                End If
            Next
            If bestKey Is Nothing Then Exit For
            Dim pair = pairKey(bestKey)
            Dim merged = pair.Item1 & pair.Item2
            Merges.Add(pair)
            If Not IdOf.ContainsKey(merged) Then
                IdOf(merged) = Vocab.Count
                Vocab.Add(merged)
            End If
            ' 全シンボル列にマージを適用する
            For Each seq In seqs
                Dim nextSeq As New List(Of String)()
                Dim i = 0
                While i < seq.Count
                    If i < seq.Count - 1 AndAlso seq(i) = pair.Item1 AndAlso seq(i + 1) = pair.Item2 Then
                        nextSeq.Add(merged)
                        i += 2
                    Else
                        nextSeq.Add(seq(i))
                        i += 1
                    End If
                End While
                seq.Clear()
                seq.AddRange(nextSeq)
            Next
        Next
    End Sub

    ''' <summary>文を「。」と改行で区切る。空文は捨てる。</summary>
    Public Shared Function SplitSentences(corpus As String) As List(Of String)
        Dim list As New List(Of String)()
        If corpus Is Nothing Then Return list
        Dim normalized = corpus.Replace(vbCrLf, vbLf).Replace(vbCr, vbLf)
        For Each chunk In normalized.Split(New Char() {ControlChars.Lf, "。"c})
            Dim s = chunk.Trim()
            If s <> "" Then list.Add(s)
        Next
        Return list
    End Function

    ''' <summary>1文字ずつに分ける。英字はまとめて読むと分かりやすいので、連続する a-z は1シンボルにする。</summary>
    Public Shared Function ToSymbols(text As String) As List(Of String)
        Dim list As New List(Of String)()
        Dim i = 0
        While i < text.Length
            Dim ch = text(i)
            If (ch >= "a"c AndAlso ch <= "z"c) OrElse (ch >= "A"c AndAlso ch <= "Z"c) Then
                Dim sb As New StringBuilder()
                While i < text.Length AndAlso ((text(i) >= "a"c AndAlso text(i) <= "z"c) OrElse (text(i) >= "A"c AndAlso text(i) <= "Z"c))
                    sb.Append(text(i))
                    i += 1
                End While
                list.Add(sb.ToString())
            Else
                list.Add(ch.ToString())
                i += 1
            End If
        End While
        Return list
    End Function

    ''' <summary>テキスト -> トークンID列。マージ表を学習した順に当てはめる。</summary>
    Public Function Encode(text As String) As List(Of Integer)
        Dim ids As New List(Of Integer)()
        If String.IsNullOrWhiteSpace(text) Then Return ids
        Dim syms = ToSymbols(text.Trim())
        ' マージを順に適用する
        For Each pair In Merges
            Dim merged = pair.Item1 & pair.Item2
            Dim nextSyms As New List(Of String)()
            Dim i = 0
            While i < syms.Count
                If i < syms.Count - 1 AndAlso syms(i) = pair.Item1 AndAlso syms(i + 1) = pair.Item2 Then
                    nextSyms.Add(merged)
                    i += 2
                Else
                    nextSyms.Add(syms(i))
                    i += 1
                End If
            End While
            syms = nextSyms
        Next
        For Each s In syms
            Dim id As Integer = UNK_ID
            If IdOf.ContainsKey(s) Then id = IdOf(s)
            ids.Add(id)
        Next
        Return ids
    End Function

    ''' <summary>トークンID列 -> テキスト。特殊トークンは飛ばす。</summary>
    Public Function Decode(ids As IEnumerable(Of Integer)) As String
        Dim sb As New StringBuilder()
        For Each id In ids
            If id = BOS_ID OrElse id = EOS_ID OrElse id = PAD_ID Then Continue For
            If id >= 0 AndAlso id < Vocab.Count Then sb.Append(Vocab(id))
        Next
        Return sb.ToString()
    End Function

    ''' <summary>コーパス全体を1本のID列にする (BOS/EOS を文ごとに入れる)。学習データの元。</summary>
    Public Function EncodeCorpus(corpus As String) As List(Of Integer)
        Dim all As New List(Of Integer)()
        For Each sent In SplitSentences(corpus)
            all.Add(BOS_ID)
            all.AddRange(Encode(sent))
            all.Add(EOS_ID)
        Next
        Return all
    End Function
End Class
