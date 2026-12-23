## Edit and rebuild the report

Edit [report/report.md](report/report.md). The report images are in
`report/images/` and the rendered file is
[output/pdf/report.pdf](output/pdf/report.pdf).

Run these commands from the repository root with Pandoc and Google Chrome:

```sh
(cd report && pandoc report.md --standalone --embed-resources --css print-form.css -o /tmp/rb-labs-report.html)
google-chrome --headless --no-pdf-header-footer --print-to-pdf="$PWD/output/pdf/report.pdf" file:///tmp/rb-labs-report.html
```

To export the comparison grid without opening a window, run
`python lab-1/main.py --save /tmp/lab1.png`.
