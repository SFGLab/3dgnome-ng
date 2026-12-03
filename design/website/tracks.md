# Custom tracks

A track is an annotation along the genome that a visitor adds to a job: a methylation level, a histone
mark, a set of peaks, a segmentation into states. A track does not change the model. The job page draws it
on the 3D chain and under the loops. The server reads every file. The browser reads none.

## Kinds

| kind | what it holds | read from | on a bead |
|---|---|---|---|
| signal | a number over a stretch | bedGraph, a Bismark coverage file, bedMethyl, bigWig | the mean over the bases of the bead that the track covers, none when it covers no base |
| intervals | stretches | BED without a small set of names | the share of the bead inside a stretch |
| states | stretches with one of a few names | BED whose fourth column has at most 30 different names | the state that covers most of the bead, none when no state covers it |

The kind follows from the file and the check states it:

- A bigWig is a signal.
- A text file whose fourth column is a number on every line is a signal, the fourth column its value. This
  is bedGraph and the coverage file of Bismark.
- A text file with eleven columns or more whose columns ten and eleven are numbers is bedMethyl. Its
  signal is column eleven, the percentage of methylated reads.
- Any other text file with three columns or more is BED. With a fourth column of at most 30 different
  names over the file it holds states. Otherwise it holds intervals.

A line whose end is not after its start is one base at its start. Bismark writes a cytosine that way. A
chromosome reads with or without the prefix `chr`. A state has the colour of column nine of its first line
when that column is `r,g,b`. Otherwise it has the next colour of the palette of states. The states are in the
order of the bases they cover over the file, the largest first. A file may be gzip compressed.

## Reading

A track reaches the server as an upload up to `UPLOAD_MAX_MB` or as the link of a bigWig. A link is read by
range requests through the proxy and the child process of `remote.py`, as a linked contact map is.
pyBigWig opens a link through libcurl. The Linux wheel of pyBigWig on PyPI is built without libcurl,
`pyBigWig.remote` is 0 in it. The image and the CI compile pyBigWig against libcurl, the build of the image
stops when `pyBigWig.remote` is 0 and a server without it refuses a link with the advice to upload the file. The
server keeps the part of the track inside the region of the request, the window, as arrays of starts,
ends and values or state numbers in reference coordinates. A check without a region is refused with the
step that sets it.

The check answers the kind, the rows in the window, the lowest and the highest value, the values at 2% and
98% of the covered bases, the states with their colours and a preview of 240 bins over the region. A
track with no row in the region fails the check with the chromosomes of the file and the fix, the genome
build or the region. A job takes no such track either.

The upload keeps its file or its link. The window is cut again from it when the region of the request is
not the one of the check.

## Tracks of the site

The catalog gives a cell type tracks of its own under `tracks`, an id each with a label, a file in the
directory of the cell type, the slot of a colour and a note. The site has the DNA methylation of GM12878
and H1 from the whole genome bisulfite experiments of ENCODE, ENCSR890UQO and ENCSR617FKV. It has the 15
state ChromHMM model of GM12878, H1 and HFFc6, ENCSR310DFZ, ENCSR573PZS and ENCSR200QWZ. ENCODE has no
methylation of HFFc6 or of another foreskin fibroblast and HFFc6 has the states alone.

`web/scripts/make_methylation_track.py` writes the methylation as a bigWig: the share of methylated
reads at each cytosine with five reads or more, from a bedMethyl file. `web/scripts/add_hosted_track.py`
copies a file into a cell type and adds it to the catalog.

The picker of a dialog offers the tracks of the cell type of the job as buttons over the field for a
file. `POST /api/uploads/hosted` reads the region from the file of the site and answers the upload of a
track, which a job then takes as it takes an uploaded one: a job of the form is private and a shared job
gets a private copy. The record of such a track has the id of the track of the site and the job keeps no
file of it. Your own cell type is offered none.

## In a job

A job holds a track as `tracks/<id>/window.npz` and `tracks/<id>/track.json` with the id, the name, the
kind, the colour, the range of the colour scale, the states, the name of the file or the link and the
time. A job holds at most 8 tracks.

The values on the beads are made when the page asks and are kept in `tracks/<id>/beads.json` once the job
is done. The positions of a job with structural variants are in the coordinates of its haplotype. The
window is moved there as genes and enhancers are: a stretch inside a deletion is dropped and a stretch
inside a duplication is there twice. The beads are those of the first structure.

A track enters a job two ways.

- The request. The Your own data dialog has a Tracks step. The job of such a request is private, as the
  job of every request with uploads is.
- Afterwards, on the job page. `POST /api/p/{token}/tracks` adds a track to a private job. `POST
  /api/jobs/{key}/tracks` on a shared job makes a private copy of the job first and adds the track to the
  copy. A shared job belongs to every visitor with the same request and takes no track. The copy has the
  files of the shared job as hard links, a token of its own and the key of its source in `origin.json`.
  It is a private job from then on: its link shows it, the sweep removes it after the retention period
  and My jobs deletes it. A job that waits, runs or failed takes no track.

The token of a private job is the right to add, change and remove its tracks.

## Routes

| route | answer |
|---|---|
| `POST /api/uploads` with the kind `track`, a cell and a region | the upload with what the check found |
| `POST /api/uploads/link` with the kind `track` | the same for the link of a bigWig |
| `POST /api/uploads/hosted` with a cell, a track of it and a region | the same for a track of the site |
| `own.tracks` of `POST /api/jobs`, a list of upload, name and colour | the tracks of a new job |
| `GET /api/{jobs,p}/{key}/tracks` | the tracks with their values on the beads |
| `POST /api/{jobs,p}/{key}/tracks` with upload, name and colour | the url of the job that has the track and the id of the track |
| `PATCH /api/p/{token}/tracks/{id}` | the track with a new name, colour or range |
| `DELETE /api/p/{token}/tracks/{id}` | nothing |

## Form

Step 6 of the form, Tracks, is optional. It lists the tracks of the request and opens the Your own data
dialog at its Tracks step. The step has each file or link with its check, what the check found drawn over
the region, a name and a colour. A new track takes the first colour that no other track of the job has.

## Page

The Structure tab has one card in the column beside the model, Colour the model by. It is one list with one
choice: the three colourings every job has, promoters and enhancers, genomic position and loop factor, then
the tracks of the job under Your tracks. The model is coloured by the row in use. The 3D view of this tab
has no colour bar of its own. A bar with three choices and a list of tracks beside it were two controls
for one question. The bar showed no choice while a track was in use.

A track row has the colour, the name and the kind with its range or its number of states. On a private job
it has a button that opens the fields of the track: the name, the colour, the two ends of the colour scale
and the removal, which takes a second step. A track of states has the colours of its states and no colour
of its own. Its fields have the name, the states with their colours and the removal. Its mark in a list
has a stripe for each of its first four states. The dialogs offer no colour for it and it takes no colour
slot from the other tracks. Without a track the card says what a track is and has the
button Add a track.

- A signal is a ramp of one hue from light at the low end of its range to dark at the high end. The range
  is the values at 2% and 98% until the visitor sets it. A bead without a value has the grey of plain
  chromatin, which is no colour of the ramp.
- Intervals colour the beads they touch. The rest is chromatin.
- States colour each bead by its state.

The legend of the model has the ramp with the two ends of the range and no data, or the states. A legend
of more than four entries, the states of a track, is a column at the left side of the model. The box at
the pointer has a line for each track with its value on the bead.

Under the loops every track is a row below genes and enhancers, drawn from the values on the beads and
following the part of the region in view. A signal is a row of bars, intervals and states are boxes.

The loop factor is a row too, between the enhancers and the tracks: every anchor with a loop is a box in
the colour of its factor, CTCF for an anchor of both as on the model. A click on the row of the loop
factor or of a track colours the model by it. A second click keeps it. A click that switched the track
off returned the model to the colouring before, which read as a switch between two colourings. Promoters
and enhancers and the genomic position are chosen in the card.

The Rows button in the head of the loops opens a list with a checkbox for each row: genes, enhancers, loop
factor and each track. An unchecked row is not drawn. It stays a colouring of the card. The button states
the count while a row is hidden, as "Rows, 3 of 5". The hidden rows of a job are kept in the browser,
`lib/hiddenRows.ts`, for the 60 jobs changed last.

Add a track opens a dialog with the Tracks step of the Your own data dialog: a file or the link of a
bigWig, the check with what it found, a preview, the name and the colour. On a shared job the dialog says
that the track goes to a private copy of the job. The page then moves to the copy and adds it to My jobs.

The move keeps what the page shows. The copy has the structures and the files of the shared job. The page
gives the answers it has about the shared job to the copy, `carryAnswers` in `api/queries.ts`, and reads
the tracks alone. The model, its view and the selection stay as they were.

A track takes one of six colours that are none of promoters, enhancers, CTCF and RNAPII: magenta, green,
indigo, amber, teal and brick. The six hold the checks of the palette validator for both themes, with
neighbours apart for a reader with a colour vision deficiency. The low end of a ramp is the hue with 62% of
white, which stays visible on the white view of the model. The high end is the hue with 30% of black.

The pieces that the form and the job page share are under `components/`: `components/tracks/` has the
colours, the strip that draws a track, the entries of a dialog and the picker. `components/upload/` has
the file row, the check line and the stylesheet of the upload dialogs. `job/tracks/` has the card, the
dialog of the job page and the rows under the loops. `model/Tracks.tsx` is the step of the form.

## Privacy

A track is a file of the visitor. It is kept and deleted as the other uploads of a private job are. The
export of My jobs has its file under `uploads/`.
