Imports System.Windows.Forms

Module Program
    <STAThread>
    Sub Main()
        ' VB.NET では ApplicationConfiguration.Initialize() は使えないため、
        ' 従来の起動処理にしています。
        Application.EnableVisualStyles()
        Application.SetCompatibleTextRenderingDefault(False)
        Application.Run(New FormMain())
    End Sub
End Module
