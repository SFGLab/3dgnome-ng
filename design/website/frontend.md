# Frontend of the site

The pages are a React app in `web/frontend/`, built with Vite to `web/frontend/dist/`. FastAPI
serves the build. Every client route returns `dist/index.html`, while the API and the files of a
job keep their own handlers. Without a build the app answers 503 with the way to build it.
`FRONTEND_DIST` points the app at another build. The Docker image builds the frontend in a Node
stage.

Development needs Node 18 or newer:

```bash
cd web/frontend
npm ci
npm test            # Vitest, the pages and their text against design/writing-rules.md
npm run dev         # Vite on port 5173, passing /api, /jobs, /p and /model to FastAPI on 8000
npm run build       # writes dist/ for FastAPI
```

A site under a path of a host, `https://host/new/`, needs `BASE_PATH=/new` twice, at the build
and on the server:

```bash
BASE_PATH=/new npm run build                 # in web/frontend
BASE_PATH=/new uvicorn gnome3d_web.app:create_app --factory
```

The build writes the path into its asset links, its router and its API requests. The server
answers every route under the path and at the root. The proxy in front may strip the path or
pass it on. The server answers 503 with both paths when the build and the server disagree. With
Docker Compose, `BASE_PATH=/new` in the environment sets both. A proxy rule for `/new/` does not
match `/new`. A second rule redirects `/new` to `/new/`.

The Model a region page at `/model` reads the JSON API: `GET /api/catalog`, `GET /api/region`,
`GET /api/preview` for the loop arcs of a region, `GET /api/settings` for the engine settings a
user may change, `POST /api/settings/ini` to read an uploaded config and `POST /api/jobs`, which
answers with the url of the job or the field a request fails on. The settings a user may change,
with their ranges, are listed in `web/gnome3d_web/engine/settings.py`. Every other setting keeps
the value of the cell type.

The page of a job at `/jobs/<key>`, or `/p/<token>` for a private job, is the explorer. It has
the Structure tab in 3D with hover, two point measurement and a gene card, the Genes, Contact
map, Loops and Log tabs and a compare view of two jobs. It reads `GET /api/jobs/<key>/` followed
by `summary`, `structure/<i>`, `annotations`, `picks`, `distance?a=&b=`, `genes`, `contacts`,
`loops`, `log` and `files.zip`, the same under `/api/p/<token>/`. The compare view reads
`GET /api/compare?a=&b=`. Results that read every structure, the picks and the gene statistics,
are written to the job directory as `explore_<name>.json`.

Step 5 of the form, Gene expression, is optional. It lists the hosted tables that
`GET /api/expression?cell=&sv_set=&sample=` returns for the cell type and the sample. A card for
a table of the user opens the Your own data dialog on its Expression step. A job with expression
has an Expression column in the Genes tab. The compare view of two such jobs reads
`GET /api/compare/expression?a=&b=`.

Under its two structures the compare view has the results, `job/compare/CompareResults.tsx`. The tables are
on the left, one tab for the 3D distance and one for the expression, each with every gene of
both jobs a page at a time. Above them a card has the main values of the selected gene and a
card the rank correlation of the two changes. The figures are an accordion on the right, under
the tables on a narrow screen: the box plot of the distance of the selected gene in the
structures of the two jobs, from `GET /api/compare/gene?a=&b=&gene=`, the plot of the change of
expression against the change of distance and the volcano plot. A row of `GET /api/compare` has
the p of a Mann-Whitney U test of the distances. The two jobs have the name of the first thing
they differ in, the cell type, the sample, the loops or the contact background. Every change
states its job. A job measures a gene to its own nearest enhancer, as enhancer3D did with the
enhancers of each cell line. Two cell types have two sets of enhancers. A change of distance
between them can come from a nearer enhancer on the genome as well as from the folding. The table
states both separations of a gene where they differ and a line counts those genes. For GM12878
against H1ESC on chr1:11.5-12.6 Mb all 37 genes have two enhancers. The option Enhancers of both
jobs only, off by default and offered to two cell types without structural variants, measures
every gene in both jobs to the nearest enhancer that overlaps in the two sets, `shared=1` on the
three compare routes. Each plot has a title and ticks on its two axes and a key of its marks. The
volcano plot has every gene of the test in the background, on a grid of 0.2 by 0.5 with each
cell once.

The Method page describes the two chains by phase where the site offers the uniform chain. Section 3 has the
beads of each chain. The anchor phase and the chain phase each give the terms both chains share, then a table
with a column for each chain and the equations of the uniform chain. Without the feature the page has no
section on the two chains, no table and no rule of the uniform chain, and its sections and figures are
numbered without them. The equations are drawn by `web/design/render_equations.py`; their TeX for a screen
reader is `src/assets/eq/tex.json`.

The Results page ends with the section Measures: the formula of each number of the page, the contacts per
pair of beads, the stratum adjusted correlation, the enhancer to promoter distance, the link to expression and
the Micro-C loops placed, drawn by the same script under the names `m_*`. The stratum adjusted correlation is
cited to HiCRep there, under the first charts, on the Help page and at the SCC of the contact map card of a
job.

## The head of a page, the icon and search engines

`src/content/pages.json` has the title and the description of every page of the app. The build copies it to
`dist/pages.json`. The server reads it and gives each page its own title, description, canonical link and the
tags of a shared link in the head of the app, `gnome3d_web/frontend.py`. A search engine gets them without
running the app. The app sets the title of the tab from the same file on every change of the page.

- The title page also carries a description of the tool as JSON-LD, with the plain name 3D-GNOME NG beside the
  name with the raised letters.
- The page of a job, the job list of a browser, a page that the configuration hides and a missing address
  carry `noindex`. The answers of the API and the files of a job carry it as a header.
- `/sitemap.xml` lists the pages a search engine may index. It needs `PUBLIC_URL`, the address of the host as
  a reader types it. Without the variable the pages have no canonical link and the site has no sitemap.
- `/robots.txt` keeps the API and the jobs out. A search engine reads that file at the root of a host alone.
  A site under a base path relies on the `noindex` marks.

`public/` holds the icon, `favicon.svg`, its PNG and ICO copies, the manifest and `og.png`, the picture of a
shared link. `og.png` is the top 1200 by 630 pixels of the title page. Make it again after a change of that
page.

A deployment replaces the scripts of the build. A tab that was open before it asks for the script of a page
by the name of the older build and gets a 404, as the page of a job does on its first visit. The app then
loads itself anew once, `src/lib/staleBuild.ts`, and the reader is on the new build.

The text is set in IBM Plex Sans, served by the site from `@fontsource/ibm-plex-sans`. Code is in JetBrains
Mono. IBM Plex Sans has no weight above 700.

The title page has two rows of examples. The first is the TNFRSF8 comparison over two columns
with the contact map. The second is the GSTM1 deletion with the comparison of VPS13D in GM12878
and H1ESC over two columns. `web/scripts/make_previews.py` draws each from its finished job, the
two cell types each at its own enhancer.

An address the site does not have gets the page of a missing address, `pages/NotFound.tsx`, with a
random chain of 404 steps. That holds for the address of a job the site lacks too. The server
answers such an address with the app and the status 404.

The Help page has a tutorial on the TNFRSF8 example with links to the finished jobs of every
example, the sample output of the site. It has sample input files for every kind of upload under
`src/assets/samples/`, cut from the hosted GM12878 data of the example region. It has a guide to
every part of a job page.

An open figure is saved as a PNG with its title, `job/export/savePng.ts`. The tables of a job,
the genes, the loops and the two tables of the comparison, are saved whole as CSV, `lib/csv.ts`.
`design/website/data.md` has the tables and the comparison.

## The contact map tab and its picture on the title page

The tab opens with the Hi-C of the cell type above and the contacts of the structures within the median bond
below, on a linear colour scale. Each half has its own range from zero to the 99th percentile of its nonzero
values. The log scale and the map of 1/(d+1)³ are choices of the card. The picture of the contacts example of
the title page, `src/assets/contacts.png`, is the tab on the job of the example with Log scale ticked, the one
place that keeps the log scale: on the linear scale a tile shows the diagonal alone.
`web/design/render_contacts.py --log` draws it from the answer of `/api/jobs/<key>/contacts`, without the bins
at the two ends that hold no contacts. The map is square and as wide as its tile, placed at the top,
`object-fit: cover` with `object-position: top`: the diagonal starts in the top left corner and the tile cuts
the bottom of the map, by the maintainer's word. Showing the map whole left white bands and stretching it to
the tile distorted the bins. Both were tried on 2026-11-24 and taken back.

## The gene and enhancer tracks under the loops

`components/FeatureTracks.tsx` draws the genes of a view in rows under its loops, as a genome browser does, and
the enhancers as boxes under them. A gene is a bar over its span with an arrowhead at the end it is read
towards and its name beside it. `packGenes.ts` gives each gene the first row that is free up to the end of its
name, four rows at most. A gene that finds no such row is drawn without its name. A gene without room for its
bar is left out and counted in the name of the track. The gene a view is about is placed first and drawn
stronger. A gene the annotation lists by its Ensembl id is placed last and drawn lighter, without a name.

The tracks are in the loop view of the job page, under the model and over the contact map, with the genes and
the enhancers of the job. Under the model a gene of the gene table of the job is a button: a click marks the
gene and its nearest enhancer in the model, as a click on a loop marks the loop. A second click lets it go. The picture of the loops of the form and of the variants dialog has the genes track.
The types of the variants of that picture are in two rows. A third type close to two others is left out.

## The view of the picture of the loops of the form

The picture shows the region with its own length on either side. The view stays where it is while the region
is drawn well in it: between an eighth and seven tenths of the view, with 3 % of the view free on either side.
A drag ends at an edge of the view at the most. A region that a drag brought there no longer fits. The view
then moves to it. Before 2026-11-25 a region at the edge of the view and under seven tenths of it kept the view, and
no drag could take the region further.

## Pairs of a visitor in the comparison

The comparison of two jobs has a tab beside the tables of the genes, Your pairs. A visitor lists pairs of
places there and the page gives the 3D distance of each pair in both jobs.

The list is text, a pair a line: two places and a name of the pair, which may be left out. A place is a
position, a region, whose middle is taken, or a gene name, whose TSS is taken. A line of six columns or more
whose columns 2, 3, 5 and 6 are whole numbers is a BEDPE line and the pair of its two regions. A pair
without a name that has a gene is shown by its two places. The list is kept in the storage of the browser
by the page path of this job, `lib/pairsList.ts`. It holds 500 pairs at most.

The list takes its lines from five places: the keyboard, a text file, the loops of either job by factor,
the stretches of an intervals or states track of this job, each paired with one place. The fifth is the
distance card of the Structure tab. Its button adds the pair it measures: the promoter and the enhancer of a
gene, the two anchors of a loop or two picked beads.

`POST /api/compare/pairs` reads the list on the server, `results/pairs.py`. A row has the mean and the SD
of the distance in the structures of each job, the ratio and the p of a Mann-Whitney U test, as a row of
the gene table has. A line that is no pair and a pair that one job does not model are answered as skipped,
each with its reason. The page lists them under the table. Positions are read as they are in both jobs,
which holds for two jobs without structural variants, as for the genes.

A click on a row marks the pair A and B in both structures with its distance in each job, in place of a
selected gene. Two jobs with no gene in common have no table of genes and the list is then on its own
under the structures.

## The structure a page opens with

A job page shows the medoid of the ensemble until the visitor chooses a structure. The other side of
a comparison shows the medoid of its job. The first view waits for the medoid and asks for no other
structure on the way. A job whose medoid the server cannot give opens on structure 1. The drawings of the
examples, `web/scripts/make_previews.py`, keep the structure whose distance is nearest the mean of the
pair they show.

## The waits of a page

A place of a page whose answer is not there yet shows a turning ring with a line that states what is
read, as "Reading structure 21." The ring and the line appear after 0.4 s. An answer that comes sooner
shows neither. `components/Unanswered.tsx` has the three pieces: `Spinner` is the ring, `Waiting` is the
ring with its line and `Unanswered` is the place of an answer, with the wait or the message of a failure.

| wait | place |
|---|---|
| the code of the app | a ring in `index.html`, styled in the file itself, which the app replaces |
| the code of the job page, a file of its own | the fallback of the `Suspense` in `App.tsx` |
| the job, the medoid, a structure | the page and the box of the model |
| the next structure | a card over the model before, which stays and is dimmed |
| the genes, the loops, the log | the tab |
| the distance of a pair in every structure | a line in a card beside the model |
| the tracks | a line in the card Colour the model by |
| the other job of a comparison, its structure, the comparison | the box of the panel and the place of the results |
| a contact map | the card over the map, as before, with the same ring |

`Waiting` has three forms. Without a kind it fills its box. `over` is a card over a view that keeps what
it showed. `line` is one line of a card.
