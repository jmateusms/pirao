/** A label that keeps the width of its bold form, so selecting a tab moves nothing. */
export function SteadyLabel({ text }: { text: string }) {
  return (
    <span className="steady" data-label={text}>
      {text}
    </span>
  )
}
