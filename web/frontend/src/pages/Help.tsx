import { DocPage } from '../components/DocPage'
import { ArrowRight, BookOpen, Download } from 'lucide-react'
import { Link } from 'react-router-dom'
import anchorsFile from '../assets/samples/anchors.bed?url'
import contactsFile from '../assets/samples/contacts.bedpe?url'
import ctcfFile from '../assets/samples/ctcf_loops.bedpe?url'
import enhancersFile from '../assets/samples/enhancers.bed?url'
import expressionFile from '../assets/samples/expression.tsv?url'
import rnapiiFile from '../assets/samples/rnapii_loops.bedpe?url'
import variantsFile from '../assets/samples/variants.vcf.gz?url'
import { hidden } from '../flags'
import { EXAMPLES as EXAMPLE_JOBS } from '../model/examples'
import { useOpenExample } from '../model/useOpenExample'
import { ROUTES } from '../routes'
import { scoped } from '../lib/css'
import sheet from './help.module.css'

const cn = scoped(sheet)

const FORMATS = [
  ['Loop anchors, BED', 'chr  start  end  orientation', 'The fourth column is the orientation of the CTCF motif, L, R or N. Use N if the orientation is unknown and for RNAPII anchors. Give the orientation on every line or on no line. The engine checks the first line to decide whether the file has this column.'],
  ['Loops, BEDPE', 'chr1  start1  end1  chr2  start2  end2  count', 'Upload one file per factor, with the CTCF file first. The count is the number of PETs. Loops between two chromosomes are skipped. A loop longer than 1 Mb is not used as a loop and is counted in the coarse contact map instead.'],
  ['Contacts, BEDPE', 'chr1  start1  end1  chr2  start2  end2  count', 'Hi-C bin pairs or ChIA-PET singletons, with an integer count. The start column is used as the position of each end. An uploaded .hic or .mcool map is converted to this format.'],
  ['Genes, GTF', 'standard GTF', 'The gene records provide the gene name and the transcription start site, TSS, which depends on the strand.'],
  ['Enhancers, BED', 'chr  start  end', 'One enhancer per line, for example from EnhancerAtlas.'],
  ['Segment split, BED', 'chr  position  position', 'Optional. The positions at which a chromosome is split into coarse segments.'],
  ['Centromeres, BED', 'chr  start  end', 'One line per chromosome.'],
  ['Structural variants, VCF', 'standard VCF, bgzip', 'See the Structural variants section.'],
  ['Gene expression, table', 'gene  length  sample_1  sample_2', 'Optional. Read counts or normalised values of RNA-seq, tab or comma separated. The length column is optional. See the Gene expression section.'],
  ['Track, signal', 'chr start end value', 'A number for each interval, such as a methylation level. The accepted formats are bedGraph, the coverage file of Bismark and bigWig. From a bedMethyl file the site reads the eleventh column, the percentage of methylated reads. Optional. The job page shows a track as colour on the model.'],
  ['Track, intervals or states', 'chr start end name', 'A BED file. If the name column has up to 30 different names, the intervals are read as states, such as a chromatin segmentation. Each state gets its own colour, taken from the ninth column if the file has one. A file with three columns, or with more than 30 names, is read as plain intervals.'],
]

const EXAMPLES = [
  ['anchors.bed', 'chr1  12062800  12064300  R\nchr1  12447900  12451100  L'],
  ['ctcf_loops.bedpe', 'chr1  12062800  12064300  chr1  12447900  12451100  7'],
  ['contacts.bedpe', 'chr1  12050000  12075000  chr1  12425000  12450000  41'],
]

const VCF = `#CHROM  POS       ID    REF  ALT    QUAL  FILTER  INFO                       FORMAT  HG00733
chr1    12101200  del1  N    <DEL>  .     PASS    SVTYPE=DEL;END=12118400    GT      0|1
chr1    12255010  ins1  N    <INS>  .     PASS    SVTYPE=INS;SVLEN=310       GT      1|1
chr1    12390500  inv1  N    <INV>  .     PASS    SVTYPE=INV;END=12402750    GT      1|0`

const EXPRESSION = `gene             length  control_1  control_2  treated_1  treated_2
ENSG00000120949  3667    1840       1722       95         121
ENSG00000116688  7402    311        290        302        335`

const SETTINGS = [
  ['target_bp_per_subanchor', '5000', '1000', 'genomic length of one chain segment, in bp'],
  ['polymer_exponent', '0', '0', 'exponent of the distance law, fitted from the Hi-C when set to 0'],
  ['background_weight', '0', '0.1', 'weight of the spring on pairs without a loop that are under 100 kb apart'],
  ['solver', 'mc', 'lbfgs', 'method for the anchor fit'],
  ['hard_wall', 'no', 'yes', 'stops chains passing through each other'],
]

/** The sample input files, the data of the TNFRSF8 example, chr1:11,500,000-12,600,000 in GM12878, as files to upload. */
const SAMPLES: [string, string, string][] = [
  ['anchors.bed', anchorsFile, 'the loop anchors with their CTCF motif orientation'],
  ['ctcf_loops.bedpe', ctcfFile, '22 CTCF ChIA-PET loops'],
  ['rnapii_loops.bedpe', rnapiiFile, '118 RNAPII ChIA-PET loops'],
  ['contacts.bedpe', contactsFile, 'the Hi-C contacts of the region in 25 kb bins'],
  ['enhancers.bed', enhancersFile, '58 enhancers'],
  ['variants.vcf.gz', variantsFile, 'a deletion, an insertion and an inversion of one made up sample, as a format example'],
  ['expression.tsv', expressionFile, 'read counts of the genes of chromosome 1, two replicates of GM12878 and two of H1ESC'],
]

/** The steps of the tutorial, on the TNFRSF8 example. */
const STEPS = [
  'Open Model a region. In step 1 choose GM12878 and type TNFRSF8 into the region field. The site finds the gene and proposes a region around it. The loops of the region are drawn under the field. Drag the box or its two edges to move the region or to change its length.',
  'In step 2 choose CTCF and RNAPII. The structures then use both loop sets.',
  'Leave step 3 at none. If you choose a call set and a sample there, the job builds the structure of one haplotype of that person.',
  'In step 4 keep the Hi-C of the cell type as the contact background.',
  'Step 5 is optional. Choose the ENCODE RNA-seq of GM12878 to see the expression of each gene beside its distances.',
  'Step 6 is optional too. There you can add tracks, your own data along the genome, which the job page shows on the model.',
  'In step 7 set the number of structures to 10 for a first look and press Build. The job page opens at once. It shows the stage of the job, the time each stage took and the place of the job in the queue. A job of this size takes about a minute.',
  'On the finished job the Structure tab shows one structure of the ensemble. Type TNFRSF8 into Find a gene. Its promoter is marked A and its nearest enhancer B. A card beside the structure gives the distance from A to B over all structures.',
  'The Genes tab lists every gene of the region with its nearest enhancer and their 3D distance. You can sort the table by a column or show only the genes that a loop joins to their enhancer.',
  'The Contact map tab shows the contacts of the structures next to the Hi-C map of the cell type and reports how well the two agree.',
  'Press Compare with another job and choose a job of the same region, for example one with CTCF loops alone. The two structures are shown side by side. The tables and figures under them show how the distance of every gene changes between the two jobs.',
  'Download all saves the structures as mmCIF files together with the tables of the job.',
]

/** The parts of a job page, each with the things it shows. */
const GUIDE: [string, string][] = [
  ['Side panel', 'The panel on the left shows the state of the job and the time it took, its region, its loops, its variants, its contact background and its expression. Use the structure field to choose one structure of the ensemble. The Medoid button selects the structure nearest to all the others, Most compact selects the one with the smallest radius of gyration and Random selects one by chance. The files of the job are listed below. Rename job gives the job a name in your list. New job from this request opens the form with the settings of this job filled in.'],
  ['Structure tab', 'The tab shows the chain in 3D with promoters in orange and enhancers in green, or coloured by genomic position. Drag to rotate it and scroll to zoom. Hover over a bead to see its genomic position. The loops of the region are shown above the structure. Click a loop to mark its two anchors and the chain between them. Type a gene name into Find a gene to mark its promoter as A and its nearest enhancer as B and to see their distance over all structures. With Measure you can click any two beads to get the distance between them. The three buttons on the right reset the view, save it as a PNG and open it in full screen.'],
  ['Genes tab', 'Each row is a gene of the region with its nearest enhancer, their separation along the genome and their 3D distance. The distance is the mean over the structures, in bead units. The last column shows the distances in the single structures as a line from the smallest to the largest with a mark at the median. A job with expression has a column for the expression level of each gene. The buttons above the table show only the genes that a loop joins to their enhancer, or only those joined by an RNAPII loop alone. The card next to the table shows the histogram of the distances and their median.'],
  ['Contact map tab', 'The map has two halves, one above and one below the diagonal. By default the upper half shows the Hi-C of the cell type and the lower half shows the contacts of the structures. A contact is a pair of beads that are no farther apart than the median bond length. Each half can also show the contacts of the structures as 1/(d+1)³ between bins, the HiCDiffusion prediction of a job that has one, or the loops. The two halves share one linear colour scale. If you tick Log scale, each half gets its own logarithmic scale. The map can show observed contacts, observed over expected contacts or the Pearson correlation of its rows. Choose the bin size, zoom with the buttons or the scroll wheel and set the colour range in the card. The card Agreement of the two halves gives the Spearman correlation between bin pairs that are the same distance apart and the SCC, the stratum adjusted correlation used by HiCRep, Yang et al., Genome Research 2017. The camera button saves the map with its axes as a PNG.'],
  ['Loops tab', 'Each row is a loop that the engine used, with its factor, its two anchors, its span and its PET count. The Show in the model button marks the loop on the structure.'],
  ['Log tab', 'The tab shows the log of the engine. It includes the fitted exponent of the distance law and the stages of the job with their times.'],
  ['Files', 'A job has one mmCIF file for each structure. The table ep.tsv lists the nearest enhancer of every gene and their distance. The file marks.json has the promoters and enhancers that are marked on the structures. The log of the engine is engine.log. A job with expression has expression.tsv with the samples it used and expression.json with their source. A job with a HiCDiffusion background has the predicted map as hicdiffusion.bedpe. The request of the job is request.json. Its stages with their times are in status.json. The side panel of a job lists every file. Download all saves them in one zip file.'],
  ['Comparison of two jobs', 'Compare with another job shows the structure of this job next to the structure of another job. You can choose the other job from your list or paste its link. The tables under the structures list the change of the enhancer to promoter distance of every gene, with the p value of a Mann-Whitney U test between the structures of the two jobs. The Gene expression section above describes the tables and figures of two jobs with expression.'],
]

const SECTIONS: [to: string, label: string][] = [
  ['tutorial', 'Tutorial'],
  ['formats', 'Input formats'],
  ['variants', 'Structural variants'],
  ['expression', 'Gene expression'],
  ['reading', 'Guide to the results'],
  ['questions', 'Questions'],
  ['running', 'Running gnome3d yourself'],
]

function QA({ q, a }: { q: string; a: string }) {
  return (
    <div className={cn('qa')}>
      <h3>{q}</h3>
      <p>{a}</p>
    </div>
  )
}

/** The finished jobs of the examples as links, the sample output of the site. */
function SampleOutput() {
  const { open, busy, error } = useOpenExample()
  return (
    <>
      {error && (
        <p className="field-error" role="alert">
          {error}
        </p>
      )}
      <ul className={cn('sample-list')} aria-label="Sample output">
        {EXAMPLE_JOBS.map((e) => (
          <li key={e.id}>
            <button type="button" className={cn('sample-link')} disabled={!!busy} onClick={() => open(e)}>
              {busy === e.id ? 'Opening the job' : e.title} <ArrowRight size={13} aria-hidden />
            </button>
            <span>{`${e.cellLabel}. ${e.description}.`}</span>
          </li>
        ))}
      </ul>
    </>
  )
}

/** A tutorial, the input formats with sample files, the guide to the results and running the engine yourself. */
export function Help() {
  const trios = !hidden('trios')
  return (
    <DocPage title="Help" sections={SECTIONS} lead={<>This page has a tutorial with sample output, the input formats with sample files, a guide to the results and instructions for running the engine on your own computer.</>}>

      <section id="tutorial">
        <h2>Tutorial</h2>
        <p className="intro">
          The tutorial goes through the TNFRSF8 example, from the form to the comparison of two jobs. Each step states what to choose. The two links below open the form with the example filled in and the page of all examples.
        </p>
        <p className={cn('tutorial-links')}>
          <Link className={cn('sample-link')} to={`${ROUTES.model}?example=TNFRSF8`}>
            The form with the example filled in <ArrowRight size={13} aria-hidden />
          </Link>
          <Link className={cn('sample-link')} to={ROUTES.examples}>
            All examples <ArrowRight size={13} aria-hidden />
          </Link>
        </p>
        <ol className={cn('steps')}>
          {STEPS.map((s) => (
            <li key={s}>{s}</li>
          ))}
        </ol>
        <h3 className={cn('example-head')}>Sample output</h3>
        <p>Each link opens a finished job with all of its result tabs. An example that nobody has opened before has to run first, which takes about a minute.</p>
        <SampleOutput />
      </section>

      <section id="formats">
        <h2>Input formats</h2>
        <p className="intro">
          Input files are plain text with one record per line. Columns are separated by tabs or spaces and positions are in base pairs on GRCh38. The server has a full set of files for each cell type. A file that you upload replaces one file of that set.
        </p>
        <table className="doc-table" aria-label="Input formats">
          <thead>
            <tr>
              <th>File</th>
              <th>Columns</th>
              <th>Notes</th>
            </tr>
          </thead>
          <tbody>
            {FORMATS.map(([file, columns, notes]) => (
              <tr key={file}>
                <td>{file}</td>
                <td>
                  <code>{columns}</code>
                </td>
                <td>{notes}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <h3 className={cn('example-head')}>Example, one CTCF loop and its anchors</h3>
        {EXAMPLES.map(([name, text]) => (
          <div key={name} className="example-file">
            <span className={cn('file-name')}>{name}</span>
            <pre className={cn('code')}>{text}</pre>
          </div>
        ))}
        <p>
          The 10 column loop files of 3D-GNOME 2.0 and 3.0, which have the motif orientations and the factor in the loop file, are not accepted. Move the orientations to the anchors file and make one loop file per factor.
        </p>
        <p>
          A track is data along the genome that the job page shows on the model. It does not change the structures. You can add tracks in step 6 of the form, or later with the Add a track button beside the model of a finished job. The site provides two kinds of tracks for its cell lines, the DNA methylation of GM12878 and H1 and the chromatin states of GM12878, H1 and HFFc6. The Add a track dialog offers them next to your own files. A file can be up to 200 MB and may be gzip compressed. For a larger bigWig, give its link and the server reads only the region from it. The job page shows each track as a row under the loops and can colour the model by it. A signal is coloured from light at low values to dark at high values, while intervals and states have their own colours. Click a row under the loops to colour the model by that row. Use the Rows button above the loops to choose the rows that are shown.
        </p>
        <p>
          To convert a .mcool map yourself, run prep_singletons.py from the 3D-GNOMEᴺᴳ repository. It writes the bin pairs within each chromosome at the bin size you choose and can downsample a deep map.
        </p>
        <h3 className={cn('example-head')}>Sample files</h3>
        <p>
          The files contain the data of the TNFRSF8 example, chr1:11,500,000-12,600,000 in GM12878. To repeat the example from uploaded files, enter that region in the form and upload the files in the Your own data dialog. The loops and the
          anchors come from 4DN and ENCODE ChIA-PET, the contacts from 4DN Hi-C, the enhancers from EnhancerAtlas 2.0 and the read counts from ENCODE RNA-seq. The Cite page lists their accessions.
        </p>
        <ul className={cn('sample-list')} aria-label="Sample files">
          {SAMPLES.map(([name, url, about]) => (
            <li key={name}>
              <a className={cn('sample-link mono')} href={url} download={name}>
                <Download size={13} aria-hidden /> {name}
              </a>
              <span>{about}</span>
            </li>
          ))}
        </ul>
      </section>

      <section id="variants">
        <h2>Structural variants</h2>
        <p>
          The site hosts four call sets, which need no upload. The 1000 Genomes set has the 3,202 samples of the 30x phased panel and the HGSVC set has 35 samples of freeze 4. Choose the set, type a sample name such as HG00096 and pick a haplotype. The 1000 Genomes set covers chromosomes 1 to 22.
        </p>
        <p>
          The SGDP set holds 277 people of the Simons Genome Diversity Project, listed by their project ids, for example S_Adygei-1. Their structural variants are imputed, not measured. The project called only single base variants. Each person was therefore assigned the structural variants of the 1000 Genomes haplotypes that match their own. The set keeps the 35,434 variants with an imputation quality, DR2, of 0.8 or more on chromosomes 1 to 22, between 3,400 and 5,400 per person. The imputation was checked on 23 people who are in both projects, with their own genomes left out of the panel. For them, 98.5% of the genotypes agree with the measured ones, 95% of the measured variant alleles were imputed and 95% of the imputed ones were measured. For variants with a frequency under 1% in the panel the two shares are 85% and 77%. These 23 people are from populations that the panel includes. Expect lower accuracy for a person from a population that the panel does not include.
        </p>
        <p>
          The HGDP set holds 911 people of 54 populations of the Human Genome Diversity Project, listed by their project ids, for example HGDP00450. Their structural variants are measured. The project called them from the sequencing reads of each person. The set has 74,965 variants on chromosomes 1 to 22, X and Y, between 3,600 and 6,300 per person. The calls do not state the copy of the chromosome that carries a variant. The site therefore places every variant of a person on the first haplotype. Choose the first haplotype for this set. A call that did not pass the quality filter of the project for a person is not applied. The 8,893 insertions of unknown length are left out.
        </p>
        <p>
          You can also upload your own VCF, compressed with bgzip. Each record needs an SVTYPE of DEL, INS, INV or DUP in its INFO field and either END or SVLEN. For an insertion the site uses the ALT sequence if the record has one. CTCF motifs in that sequence can become new anchors. A duplication is treated as a tandem duplication, with the copy right after the original. A gene inside it is listed twice, the second time as its second copy. Records of other types are skipped and the job page shows their number. With a phased genotype each allele is applied to its own haplotype.
        </p>
        <pre className={cn('code')}>{VCF}</pre>
        <p className={cn('small')}>An uploaded file and everything built from it are private. They can be opened only through the link of the job and are deleted after 14 days.</p>
      </section>

      <section id="expression">
        <h2>Gene expression</h2>
        <p>
          Gene expression from RNA-seq does not change the structures. You can add it to a job in step 5 of the form, which is optional. With it the Genes tab shows the expression of each gene
          next to its distances. The comparison of two jobs then shows the change of expression of each gene next to the change of its distance to the nearest enhancer.
        </p>
        <p>
          The server has {trios ? 'four' : 'three'} sets. ENCODE has read counts of total RNA-seq for GM12878, H1ESC and HFFc6, with two or three replicates each. A job on a cell type uses the replicates of that cell type. The
          other {trios ? 'three' : 'two'} sets are from individual people. {trios && 'One has read counts for the nine people of three 1000 Genomes trios, with a single library each. '}MAGE has TMM values for 731 people of the 1000 Genomes panel and
          GEUVADIS has RPKM values for 462. A job uses the library of a person if the sample chosen in step 3 is in the set.
        </p>
        <p>
          The RNA-seq of every person was measured on a lymphoblastoid cell line, the cell type of GM12878. The form shows a warning if you choose such a set together with H1ESC or HFFc6. In that case the expression comes from a different cell type
          than the loops.
        </p>
        <p>
          Instead of a hosted set you can upload your own table in the Expression step of the Your own data dialog. The table is tab or comma separated. Its first column is the gene, as an Ensembl id or a gene name. Every other column of numbers is a sample. A column named
          length gives the length of the gene in bp. The output of featureCounts is accepted without changes. After the upload, choose the samples for the job and state whether the values are read counts or normalised values.
        </p>
        <pre className={cn('code')}>{EXPRESSION}</pre>
        <p>
          The Genes tab shows one level for each gene, the mean over the samples of the job. Read counts with gene lengths are shown as TPM and read counts without lengths as counts per million. Normalised values are shown in their own unit.
        </p>
        <p>
          Under the two structures the comparison has two tables with every gene of both jobs, one for the 3D distance and one for the expression. Each table is on its own tab. Changes are given for the other job relative to this job. Each change
          states the job in which the value is higher or the distance is longer. A row with a p value of 0.05 or more is grey. Each job measures the distance from a gene to its own nearest enhancer. Two cell types have different sets of enhancers. If the two jobs use different enhancers for a gene, the table lists both. With the option Enhancers of both jobs only, every gene is measured to the nearest enhancer that the two jobs share. There are three figures next to the tables. The box plot shows the distance from the selected gene to its nearest enhancer in each structure of the two jobs, with the
          p value of a Mann-Whitney U test. The second figure has one point for each gene of the region. Its x axis is the change of the distance and its y axis is the change of the expression, both as the log2 ratio of the other job to this
          job. The third figure is a volcano plot of the expression test, with the change of expression on the x axis and the negative log10 of the adjusted p value on the y axis. Click a point or a table row to select the gene in both
          structures.
        </p>
        <p>
          If both jobs have read counts and at least two samples each, they are compared with DESeq2, as implemented in PyDESeq2. The test covers the genes with ten reads or more and gives a log2 fold change and an adjusted p value for each. For any other pair of jobs the comparison
          gives the ratio of the two levels without a test. This is the case for read counts with a single sample in one of the jobs and for normalised values from one set. Read counts are not compared with normalised values. Values from two different sets are not
          compared with each other.
        </p>
      </section>

      <section id="reading">
        <h2>Guide to the results</h2>
        <p className="intro">A finished job has a side panel and five tabs. The guide describes them in the order of the page and then the files and the comparison of two jobs.</p>
        {GUIDE.map(([q, a]) => (
          <QA key={q} q={q} a={a} />
        ))}
        <QA q="Bead unit" a="One bead unit is the target distance between two beads 1 kb apart, which is also the bond length. You can compare distances within a job and between jobs of one cell type." />
        <QA q="Saving tables and figures" a="The CSV button beside a table saves all of its rows, including those on its other pages. The PNG button of a figure of the comparison saves the figure with its title. The camera button saves the view of a structure or the contact map as a PNG." />
        <QA q="Expression column" a="A job with gene expression shows one level for each gene in the Genes tab, the mean over its samples. A gene that is not in the expression table has an empty cell." />
        <QA q="Genes missing from the table" a="A gene is left out if its TSS or its nearest enhancer is more than 5 kb from every bead. Beads exist only in the parts of the region that loops cover." />
        <QA q="Differences between structures" a="Each structure starts from a different random position. Parts of the region with many loops are similar across structures. Parts with few loops vary more." />
      </section>

      <section id="questions">
        <h2>Questions</h2>
        <QA q="Hi-C instead of ChIA-PET" a="You can call loops from Hi-C and upload them as your own loops, with the Hi-C as the contact background. Loops called from Hi-C are noisier than ChIA-PET loops and structures built from them are noisier too." />
        <QA q="HiCDiffusion warning" a="HiCDiffusion was trained on GM12878. For other cell types its predicted map is outside its training data." />
        <QA q="My jobs on another computer" a="The list on the My jobs page is stored in your browser. You can make a sync code on that page to share the list with your other computers, which then show the same jobs. Enter the code on the other computer or open the link that the page shows. Private jobs are added to the synced list only if you choose this when you make the code." />
        <QA q="Tracks on a job without uploads" a="A job on hosted data is shared by every visitor who sends the same request. Your files cannot be attached to it. If you add a track to such a job, the site makes a private copy of the job with the same structures and adds the track to the copy. The page then switches to the copy and the copy appears on the My jobs page. Like every private job, it is deleted after 14 days." />
        <QA q="Your own pairs in a comparison" a="The Compare with another job view has a tab called Your pairs. Enter there the pairs of places whose 3D distance you want to compare, one pair per line. Each line has two places and an optional name. A place can be a position, a region or a gene name. You can also load a BEDPE file, add the loops of either job or add the intervals of a track, each paired with one place. The table shows the distance of each pair in both jobs. Click a row to mark the pair in both structures. The distance card of the Structure tab has a button that adds its pair to the list." />
        <QA q="The structure a page opens with" a="A job page and each side of a comparison first show the medoid of the ensemble. The medoid is the structure with the smallest total distance to all the other structures after superposition. It is marked in the list of structures." />
        <QA q="Removing a job" a="The Remove button next to a job on the My jobs page removes the job from your list after you confirm. A job that was built from your uploads is also deleted from the server, with its results and those files. A job on hosted data stays on the server and its link keeps working." />
        <QA q="A copy of your data" a="The Export my data button on the My jobs page downloads one ZIP file. It contains your list, the request and the result files of every job and the files that you uploaded for your private jobs." />
        <QA q="Job runtime" a="The runtime grows with the size of the region and the number of structures. A job waits in the queue while the GPUs are busy and the job page shows its place in the queue." />
      </section>

      <section id="running">
        <h2>Running gnome3d yourself</h2>
        <p>
          The server runs the gnome3d Python package. The package runs on a CPU and uses a GPU when one is present. A run is configured with one config.ini file. The settings reference lists every key with its default, the value on this server and its meaning. The package and the code of this site are free software under the GNU General Public License, version 3.
        </p>
        <pre className={cn('code')}>{'pip install gnome3d\ngnome3d --config config.ini --region chr1:11500000-12600000 -n 10 --out models/'}</pre>
        <table className="doc-table settings" aria-label="Settings">
          <thead>
            <tr>
              <th>Key</th>
              <th>Default</th>
              <th>Server</th>
              <th>Meaning</th>
            </tr>
          </thead>
          <tbody>
            {SETTINGS.map(([key, def, server, meaning]) => (
              <tr key={key}>
                <td>
                  <code>{key}</code>
                </td>
                <td>
                  <code>{def}</code>
                </td>
                <td>
                  <code>{server}</code>
                </td>
                <td>{meaning}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <a className={cn('settings-link')} href="https://github.com/SFGLab/3dgnome-ng/blob/main/SETTINGS.md">
          <BookOpen size={13} aria-hidden /> All settings, from SETTINGS.md
        </a>
      </section>
    </DocPage>
  )
}
