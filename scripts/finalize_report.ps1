# Opens the generated report in Word (hidden), refreshes the table of contents,
# saves it, exports a PDF, and prints the page count.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\finalize_report.ps1
$ErrorActionPreference = "Stop"
$docx = (Resolve-Path "$PSScriptRoot\..\docs\Edge_AI_Project_Report.docx").Path
$pdf  = [IO.Path]::ChangeExtension($docx, ".pdf")
Write-Host "starting Word"
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    Write-Host "opening"
    $doc = $word.Documents.Open($docx, $false, $false, $false)
    Write-Host "updating contents"
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
    Write-Host "counting"
    Write-Host ("pages: " + $doc.ComputeStatistics(2) + ", words: " + $doc.ComputeStatistics(0))
    Write-Host "saving"
    $doc.Save()
    Write-Host "exporting PDF"
    $doc.ExportAsFixedFormat($pdf, 17)
    $doc.Close($false)
    Write-Host "PDF: $pdf"
} finally {
    $word.Quit()
}
