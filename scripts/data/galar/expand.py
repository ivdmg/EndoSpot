"""Rebuild the budgeted Dresden selection and extract the required original PNGs."""
from range_extract import main
import prepare

if __name__=='__main__':
    prepare.main()
    main()
