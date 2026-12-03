/**
 * The shapes of the server's answers, by the names the pages use. They come from schema.d.ts,
 * which `npm run api` generates from the description of the server.
 */
import type { components } from './schema'

type Shapes = components['schemas']

export type Catalog = Shapes['CatalogInfo']
export type CellType = Shapes['CellTypeInfo']
/** A track the site holds for a cell type, which a job may take. */
export type HostedTrack = Shapes['HostedTrackInfo']
/** A gene the region field suggests. */
export type GeneHit = Shapes['GeneHit']
export type Region = Shapes['RegionInfo']
/** A loop of a preview is its two anchor middles, its PET count and the outer edges of its anchors. */
export type Preview = Shapes['Preview']
export type Setting = Shapes['Setting']
export type SettingGroup = Shapes['SettingGroup']
/** A hosted expression table a job can take. */
export type ExpressionOption = Shapes['ExpressionOption']
export type VariantRow = Shapes['VariantRow']
export type VariantCheck = Shapes['VariantCheck']
export type JobStatus = Shapes['Status']
export type JobState = Shapes['JobState']
/** A sample of a call set. An unknown field is an empty string and so is a parent the set does not hold. */
export type SampleRow = { sample: string; sex: string; population: string; superpopulation: string; father: string; mother: string }

export type FileInfo = Shapes['FileSize']
export type Summary = Shapes['Summary']
export type Structure = Shapes['Structure']
export type Annotations = Shapes['Annotations']
export type Loop = Shapes['Loop']
export type Distance = Shapes['Distance']
export type GeneRow = Shapes['GeneRow']
export type Picks = Shapes['Picks']
/** The two maps of a contact map view. The server sends each symmetric map once and `jobApi` gives whole maps. */
export type Contacts = Shapes['ContactMaps']
/**
 * The genes two jobs share. `ratio` is the distance of b over a and `p` that of a Mann-Whitney U
 * test of the distances in their structures, null with one structure on a side. A job measures a
 * gene to its own nearest enhancer. `linear_bp` is the separation in a and `linear_bp_b` in b.
 * `differ` counts the genes with two enhancers. With `shared` both jobs measure the nearest of the
 * `shared_enhancers` that the two have.
 */
export type Compare = Shapes['DistanceChanges']
/** The listed pairs of places with their distances in two jobs, and the lines of the list that gave no pair. */
export type PairChanges = Shapes['PairChanges']
export type PairChange = Shapes['PairChange']
/** The stretches of an intervals or states track. */
export type TrackIntervals = Shapes['TrackIntervals']
/** The enhancer to promoter distance of one gene in each structure of two jobs. */
export type GeneDistances = Shapes['GeneDistances']
/**
 * The expression of job b against job a for the genes both have. `distance` is log2 of the enhancer
 * to promoter distance of b over a, `log2fc` the log2 fold change of the expression and `padj` its
 * adjusted p, null for a gene without a test. `mode` is deseq2, ratio or none and `reason` explains
 * a mode other than deseq2. `volcano` has every gene of the test as [log2 fold change, -log10
 * adjusted p], kept within `fold` and `p`, null without a test.
 */
export type ExpressionCompare = Shapes['ExpressionChanges']

export type UploadKind = Shapes['UploadResult']['kind']
export type CheckError = Shapes['ProblemFound']
export type UploadResult = Shapes['UploadResult']
/** A loop of an upload inside a region, as its two anchor middles and its count. */
export type LoopDrawn = [number, number, number]

/** A track of a job with its values on the beads. */
export type Track = Shapes['Track']
/** What the check of a track found in the region. */
export type TrackFound = Shapes['TrackFound']
export type TrackState = Shapes['State']
/** The job that has a new track, a private copy for a track sent to a shared job. */
export type TrackAdded = Shapes['TrackAdded']

export type ListedJob = Shapes['ListedJob']
export type SharedList = Shapes['SharedList']
