import { DocPage } from '../components/DocPage'
import { scoped } from '../lib/css'
import sheet from './privacy.module.css'

const cn = scoped(sheet)

const SECTIONS = [
  ['short', 'In short'],
  ['browser', 'In your browser'],
  ['server', 'On the server'],
  ['genetic', 'Genetic data'],
  ['rights', 'Controller and your rights'],
] as const

const STORED: [string, string, string][] = [
  ['Job requests', 'The region, the cell type, the loops and the settings of a job on hosted data. The link of a job is not secret. An example opens the same job for everyone.', 'no time limit'],
  ['Uploaded files and their jobs', 'A VCF, loops, anchors, contacts, enhancers, an expression table or tracks that you upload and the job made from them. The job is private and can be opened only through its link. A track that you add to a job on hosted data is stored in a private copy of that job.', '14 days, or until you delete the job on the My jobs page'],
  ['Synced job lists', 'The links and the names of the jobs on a list that has a sync code. Links to private jobs are included only if you chose to include them. If you remove a job, the list keeps its link and the time of the removal. Your other computers use this record to remove the job from their lists too.', 'until you ask for removal'],
  ['Links to contact maps', 'The address of a contact map that you give in place of an upload. The server reads the file from that address.', 'with the job'],
  ['Server log', 'The IP address, the time and the address of each request, written by the web servers of the faculty for the operation and the security of the service.', 'set by the faculty'],
]

/** The privacy notice, with the data the site stores, its place, its retention and the rights under the GDPR. */
export function Privacy() {
  return (
    <DocPage title="Privacy" sections={SECTIONS} lead={<>This notice explains what the site stores about you and your data and for how long. It also lists your rights under the General Data Protection Regulation of the EU, the GDPR.</>}>

      <section id="short">
        <h2>In short</h2>
        <ul className={cn('privacy-points')}>
          <li>The site sets no cookies and does no tracking or analytics.</li>
          <li>It asks for no name and no e-mail address and it has no accounts.</li>
          <li>Files that you upload are private and are deleted after 14 days. You can delete them earlier on the My jobs page.</li>
          <li>You can download a copy of your data as one file on the My jobs page.</li>
          <li>The pages load no fonts, scripts or images from other companies.</li>
        </ul>
      </section>

      <section id="browser">
        <h2>In your browser</h2>
        <p>
          The site stores three things in your browser, on your own computer. They are the theme you chose, the list of the My jobs page with the jobs that you removed from it and the sync code of that list if you made one. The pages need them to work. They stay on your computer and the list is sent to the server only if you make a sync code. Clearing the site data in your browser removes all three.
        </p>
      </section>

      <section id="server">
        <h2>On the server</h2>
        <table className={cn('privacy-table')}>
          <thead>
            <tr>
              <th>Data</th>
              <th>Content</th>
              <th>Kept for</th>
            </tr>
          </thead>
          <tbody>
            {STORED.map(([name, content, kept]) => (
              <tr key={name}>
                <td className={cn('privacy-name')}>{name}</td>
                <td>{content}</td>
                <td>{kept}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p>The data is used to compute the models you ask for and to show them to you. It is not sold, not shared with other parties and not used for anything else.</p>
      </section>

      <section id="genetic">
        <h2>Genetic data</h2>
        <p>
          A VCF of a person contains genetic data, which is a special category under the GDPR. Upload such a file only if you have the right to process it. Prefer a file that cannot be linked to an identified person. The site reads the file only to build your job and deletes it with the job
          after 14 days.
        </p>
      </section>

      <section id="rights">
        <h2>Controller and your rights</h2>
        <p>
          The controller of the data is Warsaw University of Technology, Politechnika Warszawska, Pl. Politechniki 1, 00-661 Warszawa, Poland. The site is run by the Laboratory of Functional and Structural Genomics at its Faculty of Mathematics and Information Science.
        </p>
        <p>
          You can use two of these rights on the My jobs page without sending a request. The Remove button removes a job from your list. A job that was built from your uploads is then also deleted from the server, with its results and the uploaded files. The Export my data button downloads one ZIP file with your list, the request and the result files of every job and the files that you uploaded. A job on hosted data contains none of your files and stays on the server.
        </p>
        <p>
          You can ask for access to the data that concerns you, for its correction, for its deletion or for a limit on its use. You can object to its use. To have a synced list or a job on hosted data deleted, send its code or its link. Write to the Data Protection Officer of the university at{' '}
          <a href="mailto:iod@pw.edu.pl">iod@pw.edu.pl</a>.
        </p>
        <p>You can also lodge a complaint with the President of the Personal Data Protection Office of Poland, UODO.</p>
      </section>
    </DocPage>
  )
}
